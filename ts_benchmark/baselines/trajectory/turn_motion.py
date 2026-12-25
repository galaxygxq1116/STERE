"""Causal motion from time-indexed signed reversal proposals."""
import torch
from torch import nn
from torch.nn import functional as F
from .turn_dynamics import risk_features, propagate


def motion_inputs(states):
    f, dx, prev = risk_features(states, True)
    raw, base, ref = [states[k] for k in ("raw", "flat", "reference")]
    unit = states["history"][:, 1:2].clamp_min(0.03)
    residual = raw - ref
    changes = residual.diff(dim=1, prepend=torch.zeros_like(raw[:, :1]))
    signals = torch.stack(
        (
            (base - ref) / unit,
            (raw - base) / unit,
            changes / unit,
            (prev * dx) / unit.square(),
            dx.abs() / unit - prev.abs() / unit,
        ),
        -1,
    )
    return base, torch.cat([f, signals.clamp(-6, 6)], -1), unit


def align(values):
    # Each observation at t contributes only to t, t+1 and t+2.
    # Combine overlapping lead estimates without assuming independence.
    a, b, c = values.unbind(-1)
    n = a.size(1)
    count = torch.arange(1, n + 1, device=a.device).clamp_max(3)
    return (a + F.pad(b, (1, 0))[:, :n] + F.pad(c, (2, 0))[:, :n]) / count


class TurnMotion(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(19))
        self.register_buffer("std", torch.ones(19))
        self.encode = nn.Sequential(
            nn.Linear(19, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 9)
        )
        self.motion = nn.Parameter(torch.tensor([0.0, -0.7, -0.5]))
        with torch.no_grad():
            self.encode[-1].weight.mul_(0.25)
            self.encode[-1].bias.copy_(torch.tensor([-3.0] * 3 + [0.0] * 6))

    def issue(self, f):
        occurrence, polarity, scale = self.encode(((f - self.mean) / self.std).clamp(-6, 6)).chunk(
            3, -1
        )
        return occurrence, polarity, F.softplus(scale).clamp_max(6.0)

    def decode(self, base, unit, issued, override=None):
        risk, sign, amplitude = issued
        confidence = risk.sigmoid()
        signed = torch.tanh(0.5 * sign)
        if override is not None:
            confidence, signed, amplitude = override(confidence, signed, amplitude)
        strength = align(confidence * signed * amplitude)
        gain, release, carry = self.motion.unbind()
        drive = (
            2
            * gain.sigmoid()
            * unit
            * (strength - release.sigmoid() * F.pad(strength[:, :-1], (1, 0)))
        )
        return base + propagate(drive, (0.85 * carry.sigmoid()).expand_as(drive))

    def forward(self, states):
        base, x, scale = motion_inputs(states)
        return self.decode(base, scale, self.issue(x))

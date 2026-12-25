"""Single-trajectory motion propagation with a supervised change in inertia."""
import torch
from torch import nn
from torch.nn import functional as F


def risk_features(states, with_width):
    point, history, tail = states["flat"], states["history"], states["tail"]
    path = torch.cat((tail, point), 1)
    steps = path.diff(dim=1)
    delta = steps[:, 6:]
    previous = steps[:, 5:-1]
    recent = (path[:, 6:-1] - path[:, 3:-4]) / 3
    sd = history[:, 1:2].clamp_min(0.01)
    lead = torch.arange(point.size(1), device=point.device, dtype=point.dtype)[None].log1p()
    # No normalization by requested horizon. History budget is known at origin.
    width = states["width"].clamp_min(1e-6).log() if with_width else (history[:, 3:4] + 0.01).log()
    values = [(history[:, i : i + 1] + 0.01).log() for i in range(4)]
    values.extend(
        [
            lead,
            previous / sd,
            previous.abs() / sd,
            recent / sd,
            delta / sd,
            delta.abs() / sd,
            (delta - previous) / sd,
            point,
            states["candidate"].float(),
            width,
        ]
    )
    return torch.stack(torch.broadcast_tensors(*values), dim=-1).clamp(-8, 8), delta, previous


def propagate(drive, retention):
    """Parallel inclusive scan for h[t] = drive[t] + retention[t] * h[t-1]."""
    y, a = drive, retention
    stride = 1
    while stride < drive.size(1):
        y = torch.cat((y[:, :stride], y[:, stride:] + a[:, stride:] * y[:, :-stride]), 1)
        a = torch.cat((a[:, :stride], a[:, stride:] * a[:, :-stride]), 1)
        stride *= 2
    return y


class TurnDynamics(nn.Module):
    """The risk modulates velocity carry, innovation gain and displacement decay."""

    def __init__(self, mode):
        super().__init__()
        assert mode in ("static", "control", "width", "free")
        self.mode = mode
        self.register_buffer("center", torch.zeros(14))
        self.register_buffer("scale", torch.ones(14))
        self.net = nn.Sequential(nn.Linear(14, 16), nn.SiLU(), nn.Linear(16, 1))
        self.coefficients = nn.Parameter(torch.zeros(2, 3))
        nn.init.constant_(self.net[-1].bias, -2.0)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.2)

    def prepare(self, states):
        return risk_features(states, self.mode in ("free", "width"))

    def move(self, flat, feat, delta, prev, fixed=None):
        logits = self.net(((feat - self.center) / self.scale).clamp(-6, 6)).squeeze(-1)
        gate = logits.sigmoid()
        if self.mode == "static":
            gate = torch.full_like(gate, 0.5)
        if fixed is not None:
            gate = torch.full_like(gate, float(fixed))
        a, b = self.coefficients.unbind()
        raw = a + (b - a) * gate[..., None]
        gain, momentum, decay = raw.unbind(-1)
        drive = 0.75 * (gain.tanh() * delta + momentum.tanh() * prev)
        extra = propagate(drive, 0.9 * decay.sigmoid())
        return flat + extra, logits

    def forward(self, states):
        return self.move(states["flat"], *self.prepare(states))[0]

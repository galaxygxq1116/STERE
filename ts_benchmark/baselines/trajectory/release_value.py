"""Intervene on one channel's newly released displacement, before propagation."""
import torch
from torch import nn
from torch.nn import functional as F
from .evidence_clock import WINDOW, inputs
from .duration_motion import trailing

MODES = ("constant_value", "direct_fit", "point_value", "exo_value", "state_value")
WIDTH = 16


def release_history(p, mass):
    # Position k is the contribution, received now, of a proposal k steps ago.
    h = p.size(1)
    return torch.stack([F.pad(p * mass[..., k], (0, 0, k, 0))[:, :h] for k in range(WINDOW)], -1)


def correction(released, action):
    return trailing((released * action).sum(2), 8)


def signals(clock, args):
    base, feat, unit, ext, target, support, variation, corr = args
    before, _, p, threshold, mass = clock.details(*args)
    incoming = release_history(p, mass)
    r = incoming.sum(-1)
    pred = before + trailing(r.sum(-1), 8)
    step, innov = ext.chunk(2, 2)
    norm = unit.unsqueeze(-1)
    strength = incoming.abs().sum(-1).clamp_min(1e-7)
    age = torch.arange(WINDOW, device=p.device, dtype=p.dtype) / (WINDOW - 1)
    orientation = (r / norm * 20).tanh()
    common = [
        orientation,
        orientation.abs(),
        (r / strength).clamp(-1, 1),
        (age * incoming.abs()).sum(-1) / strength,
        step.abs().tanh(),
        innov.abs().tanh(),
        variation.tanh(),
        support[..., 0],
        threshold / 4.5,
        (r.sum(2, keepdim=True) / norm * 10).tanh().expand_as(r),
    ]
    exo = [
        step.tanh(),
        innov.tanh(),
        (step - innov).abs().tanh(),
        step.abs().mean(2, keepdim=True).tanh().expand_as(r),
        step.tanh() * orientation,
        innov.tanh() * orientation,
    ]
    state = [orientation * target[:, :, j : j + 1].tanh() for j in (0, 1, 2, 3, 4)]
    state.append(corr * step.tanh() * orientation)
    return pred, r, torch.stack(common + exo, -1), torch.stack(common + state, -1)


def marginal(pred, y, r, horizon=8):
    """Signed advantage of the best change over keeping a release.
    One unit release is added to each of the next 8 points with weight 1/8.
    """
    n = r.size(1)
    err = F.pad(pred - y, (0, horizon - 1)).unfold(1, horizon, 1)
    valid = (n - torch.arange(n, device=r.device)).clamp_max(horizon)
    use = torch.arange(horizon, device=r.device) < valid[:, None]
    b = r.unsqueeze(-1) / 8
    diff = err.unsqueeze(2)
    ref = diff.abs()
    drop = ((ref - (diff - b).abs()) * use[None, :, None]).sum(-1)
    double = ((ref - (diff + b).abs()) * use[None, :, None]).sum(-1)
    normalizer = r.abs() * (valid[None, :, None] / 8)
    label = (double.relu() - drop.relu()) / normalizer.clamp_min(1e-7)
    return label.clamp(-1, 1), normalizer, drop, double


class ReleaseValue(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.bias = nn.Parameter(torch.zeros(channels))
        self.weight = (
            None if mode == "constant_value" else nn.Parameter(torch.zeros(channels, WIDTH))
        )

    def forward(self, exo, state):
        if self.weight is None:
            return self.bias.tanh().expand_as(exo[..., 0])
        f = exo if self.mode == "exo_value" else state
        return (self.bias + (f * self.weight).sum(-1)).tanh()


class ValueDecoder(nn.Module):
    def __init__(self, clock, value, alpha):
        super().__init__()
        self.clock, self.value, self.alpha = clock, value, alpha

    def forward(self, d, x, z, gen):
        pred, r, exo, state = signals(self.clock, inputs(d, x, z, gen))
        return pred + correction(r, self.alpha * self.value(exo, state))


class AsymmetricValueDecoder(ValueDecoder):
    """Separate validation strengths for weakening and boosting responses."""

    def __init__(self, clock, value, down, up):
        super().__init__(clock, value, down)
        self.up = up

    def forward(self, d, x, z, gen):
        pred, r, exo, state = signals(self.clock, inputs(d, x, z, gen))
        a = self.value(exo, state)
        return (
            pred
            + self.alpha * correction(r, a.clamp_max(0))
            + self.up * correction(r, a.clamp_min(0))
        )

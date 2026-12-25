"""Redistribute a signed release over eight steps, keeping its direction."""
import torch
from torch import nn
from torch.nn import functional as F
from .evidence_clock import inputs
from .duration_motion import trailing
from .release_value import release_history
from .signed_response import context as old_context

MODES = (
    "gain_point",
    "both_point",
    "gain_local",
    "timing_local",
    "both_local",
    "both_mixed",
    "gain_mixed",
)


def context(clock, args, return_budget=False):
    # Keep the same predictors as signed_response. Recover the net release
    # from the exact current clock values, not by differencing a smooth trace.
    values = clock.details(*args)

    class Cached:
        def details(self, *unused):
            return values

    ref, flow, budget, features = old_context(Cached(), args)
    q = release_history(values[2], values[4]).sum(-1).sum(2)
    if return_budget:
        return ref, flow, q, features, budget
    return ref, flow, q, features


def propagate(q, gain, tilt):
    # Mass g*q is split over two adjacent four-step intervals. The temporal
    # centroid of an isolated response is 3.5 - 2*tilt steps after release.
    v = q * gain
    early = v * tilt
    return trailing(v, 8) + (trailing(early, 4) - trailing(early, 8))


class LocalResponse(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.net = nn.Sequential(nn.Linear(5 * channels + 8, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, q, f):
        g, t = self.net(f).unbind(-1)
        if self.mode.startswith("gain_"):
            g, t = (g + t) * (0.5**0.5), torch.zeros_like(t)
        elif self.mode.startswith("timing_"):
            g, t = torch.zeros_like(g), (g + t) * (0.5**0.5)
        gain = 1 + g.tanh()
        tilt = t.tanh()
        return propagate(q, gain, tilt), gain, tilt


class EvolutionDecoder(nn.Module):
    def __init__(self, clock, head, alpha=1.0):
        super().__init__()
        self.clock, self.head, self.alpha = clock, head, alpha

    def forward(self, d, x, z, gen):
        ref, flow, q, f = context(self.clock, inputs(d, x, z, gen))
        return ref + flow + self.alpha * (self.head(q, f)[0] - flow)


class FixedTimeDecoder(nn.Module):
    """Use the validation time profile and the learned per-release amplitude."""

    def __init__(self, clock, head, tilt):
        super().__init__()
        if head.mode != "both_local" or not -1.0 <= tilt <= 1.0:
            raise ValueError("Expected a local dual-output head and a tilt in [-1,1]")
        self.clock, self.head = clock, head
        self.register_buffer("tilt", torch.tensor(float(tilt)))

    def forward(self, d, x, z, gen):
        ref, _, q, f = context(self.clock, inputs(d, x, z, gen))
        gain = 1 + self.head.net(f)[..., 0].tanh()
        return ref + propagate(q, gain, self.tilt)

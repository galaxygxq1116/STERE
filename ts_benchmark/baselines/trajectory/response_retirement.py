"""Withdraw the still-active part of an individual exogenous onset on re-entry."""
import torch
from torch import nn
from torch.nn import functional as F
from .evidence_clock import WINDOW, inputs
from .local_evolution import context, propagate

SPAN = WINDOW + 7
MODES = ("constant", "exo_stop", "state_stop")


def reentry(x, z):
    # Use exactly the boundary defining initial evidence. An oversized
    # reversal across the entire historical range also counts as a return.
    raw = torch.cat([x[:, -3:, 1:], z], dim=1)
    pre = raw[:, :-1].unfold(1, 3, 1)
    edge = pre[..., 2]
    side = (z - edge).sign()
    bound = torch.where(side > 0, pre.amax(-1), pre.amin(-1))
    post = F.pad(z, (0, 0, 0, SPAN - 1)).unfold(1, SPAN, 1)
    margin = side[..., None] * (post - bound[..., None])
    age = torch.arange(SPAN, device=z.device)
    valid = torch.arange(z.size(1), device=z.device)[:, None] + age < z.size(1)
    back = (margin <= 0) & valid[None, :, None, :] & (age > 0)
    first = torch.where(back, age, SPAN).amin(-1)
    return first, side, (z - edge).abs(), margin, valid


def paths(p, mass, gain, tilt):
    # [batch, onset, channel, age]. A release of age j uses the gain at
    # onset+j. Distribute it over the next 8 steps with the saved profile.
    g = F.pad(gain, (0, WINDOW - 1)).unfold(1, WINDOW, 1)
    v = p[..., None] * mass * g.unsqueeze(2)
    lag = (
        torch.arange(SPAN, device=p.device)[None, :]
        - torch.arange(WINDOW, device=p.device)[:, None]
    )
    kernel = torch.where(lag < 4, 1 + tilt, 1 - tilt) * ((lag >= 0) & (lag < 8)) / 8
    return v @ kernel.to(p.dtype)


def align(v):
    # Add along the onset+age diagonals, without looking at later onsets.
    n = v.size(1)
    parts = v.sum(2)
    return sum(F.pad(parts[:, :, j], (j, 0))[:, :n] for j in range(SPAN))


def signals(clock, head, tilt, d, x, z, gen):
    args = inputs(d, x, z, gen)
    values = clock.details(*args)

    class Cached:
        def details(self, *unused):
            return values

    ref, flow, q, f = context(Cached(), args)
    gain = 1 + head.net(f)[..., 0].tanh()
    fixed = ref + propagate(q, gain, tilt)
    p, mass = values[2], values[4]
    first, side, size, margin, valid = reentry(x, z)
    path = paths(p, mass, gain, tilt) * valid[None, :, None, :]
    age = torch.arange(SPAN, device=x.device)
    since = age - first[..., None]
    tail = path * (since >= 0)
    # Only use the first observed return at or before the affected output.
    # An onset with no visible return has zero removable mass.
    ix = (torch.arange(z.size(1), device=x.device)[None, :, None] + first).clamp_max(z.size(1) - 1)

    def sample(v):
        return v.expand_as(z).gather(1, ix)

    unit, ext, target, support, variation, corr = args[2:]
    step, innov = ext.chunk(2, 2)
    depth = -margin.gather(-1, first.clamp_max(SPAN - 1)[..., None]).squeeze(-1)
    common = [
        first.float() / SPAN,
        (depth / gen.usual).tanh(),
        (size / gen.usual).tanh(),
        (-sample(step) * side).tanh(),
        support[..., 0],
        (p.abs() / unit.unsqueeze(-1) * 10).tanh(),
    ]
    exo = [variation.tanh(), (-side * sample(innov)).tanh(), step.tanh(), side]
    state = [p.sign() * sample(target[:, :, j : j + 1]).tanh() for j in (1, 2, 3, 4)]
    return (
        fixed,
        ref,
        path,
        tail,
        since,
        torch.stack(common + exo, -1),
        torch.stack(common + state, -1),
    )


class StopRule(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.bias = nn.Parameter(torch.zeros(()))
        if mode != "constant":
            self.weight = nn.Parameter(torch.zeros(10))

    def forward(self, exo, state):
        if self.mode == "constant":
            return self.bias.expand_as(exo[..., 0])
        f = state if self.mode == "state_stop" else exo
        return self.bias + (self.weight * f).sum(-1)


class RetirementDecoder(nn.Module):
    def __init__(self, clock, head, tilt, rule):
        super().__init__()
        self.clock, self.head, self.rule = clock, head, rule
        self.register_buffer("tilt", torch.as_tensor(tilt, dtype=torch.float32))

    def forward(self, d, x, z, gen):
        pred, _, _, tail, _, exo, state = signals(self.clock, self.head, self.tilt, d, x, z, gen)
        amount = self.rule(exo, state).sigmoid()
        return pred - align(tail * amount.unsqueeze(-1))

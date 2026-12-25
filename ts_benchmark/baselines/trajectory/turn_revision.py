"""Accept or withhold the incremental signed turn impulse before propagation."""
import torch
from torch import nn
from torch.nn import functional as F
from .turn_motion import motion_inputs, align
from .turn_dynamics import propagate
from .local_evolution import context, propagate as distribute
from .evidence_clock import inputs

MODES = ("direct", "exo_value", "state_value", "aug_value", "aug_direct")
SPAN = 6


def strength(issued):
    risk, sign, size = issued
    return align(risk.sigmoid() * torch.tanh(0.5 * sign) * size)


def transport(v, motion):
    gain, release, carry = motion.unbind()
    drive = 2 * gain.sigmoid() * (v - release.sigmoid() * F.pad(v[:, :-1], (1, 0)))
    return propagate(drive, 0.85 * carry.sigmoid().expand_as(drive))


def kernel(motion):
    # Impulse response of transport, for supervision only.
    gain, release, carry = motion.unbind()
    r = 0.85 * carry.sigmoid()
    tail = (r - release.sigmoid()) * r ** torch.arange(SPAN - 1, device=r.device)
    return 2 * gain.sigmoid() * torch.cat([r.new_ones(1), tail])


def comparison(clock, head, tilt, d, x, z, gen):
    # Keep the raw/filtered discrepancy out of the slow response entirely.
    neutral = dict(d, raw=d["flat"])
    args = inputs(neutral, x, z, gen)
    flat, f0, unit, ext = args[:4]
    values = clock.details(*args)

    class Cached:
        def details(self, *unused):
            return values

    ref, _, q, features = context(Cached(), args)
    gain = 1 + head.net(features)[..., 0].tanh()
    start = ref + distribute(q, gain, tilt)
    base = strength(values[1])
    detail = strength(clock.issue(motion_inputs(d)[1]))
    delta = detail - base
    gap = (d["raw"] - flat) / unit
    prev = F.pad(gap[:, :-1], (1, 0))
    step, innov = ext.chunk(2, 2)
    a = step.abs().amax(2)
    b = innov.abs().amax(2)
    common = [
        gap.tanh(),
        gap.abs().tanh(),
        (gap - prev).tanh(),
        prev.tanh(),
        d["candidate"].float(),
        a.tanh(),
        b.tanh(),
        (10 * delta.abs()).tanh(),
    ]
    exo = [
        step.mean(2).tanh(),
        innov.mean(2).tanh(),
        step.abs().mean(2).tanh(),
        (step - innov).abs().amax(2).tanh(),
        (gap * prev).tanh(),
        (gap - prev).abs().tanh(),
    ]
    # The target trace uses history up to forecast origin, then filtered estimates.
    path = torch.cat([d["tail"], flat], 1)
    curr = path[:, 7:]
    speed = (curr - path[:, 6:-1]) / unit
    last = (path[:, 6:-1] - path[:, 5:-2]) / unit
    trend = (path[:, 6:-1] - path[:, 3:-4]) / (3 * unit)
    side = delta.sign()
    state = [
        side * speed.tanh(),
        side * last.tanh(),
        side * trend.tanh(),
        side * (speed - last).tanh(),
        side * (base * 10).tanh(),
        (last * speed).tanh(),
    ]
    return start, unit * delta, torch.stack(common + exo, -1), torch.stack(common + state, -1)


class Revision(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.net = nn.Sequential(nn.Linear(14, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, exo, state):
        return self.net(exo if self.mode == "exo_value" else state).squeeze(-1)


class RevisionDecoder(nn.Module):
    def __init__(self, clock, head, tilt, revision):
        super().__init__()
        self.clock, self.head, self.revision = clock, head, revision
        self.register_buffer("tilt", torch.as_tensor(tilt, dtype=torch.float32))

    def forward(self, d, x, z, gen):
        base, change, ex, st = comparison(self.clock, self.head, self.tilt, d, x, z, gen)
        return base + transport(change * self.revision(ex, st).sigmoid(), self.clock.motion)


def near_weight(flat, period):
    # The history covers the forecast origin; shrink the early turn correction.
    lead = torch.arange(flat.shape[1], device=flat.device, dtype=flat.dtype)
    return 0.5 * torch.exp(-lead / period)


class PairedDecoder(RevisionDecoder):
    def forward(self, d, x, z, gen):
        base, v, ex, st = comparison(self.clock, self.head, self.tilt, d, x, z, gen)
        extra = transport(v * self.revision(ex, st).sigmoid(), self.clock.motion)
        flat, features, u = motion_inputs(dict(d, raw=d["flat"]))
        turn = self.clock.decode(flat, u, self.clock.issue(features)) - flat
        return base + extra - near_weight(flat, gen.period) * (turn + extra)

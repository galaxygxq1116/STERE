"""Generate signed turn proposals on the filtered trajectory before propagation."""
import torch
from torch import nn
from torch.nn import functional as F
from .turn_dynamics import propagate
from .turn_revision import transport
from .evidence_clock import inputs
from .local_evolution import context, propagate as distribute

MODES = ("generate", "instant", "forecast", "no_ext")


def features(clock, head, tilt, d, x, z, gen, cut):
    # Keep the slow displacement only. The prior turn encoder still conditions
    # the slow-release features, but its fast trajectory is not added.
    args = inputs(dict(d, raw=d["flat"]), x, z, gen)
    flat, f, unit, ext = args[:4]
    _, _, q, ctx = context(clock, args)
    gain = 1 + head.net(ctx)[..., 0].tanh()
    base = flat + distribute(q, gain, tilt)
    step = base.diff(dim=1, prepend=d["tail"][:, -1:]) / cut
    # Historical slopes into/out of this phase from complete, observed cycles.
    hist = x[:, :, 0].diff(dim=1) / cut
    p = gen.period
    cycles = min(5, (hist.size(1) - 1) // p)
    lag = hist[:, -cycles * p :].reshape(len(hist), cycles, p)
    lag_next = hist[:, -cycles * p + 1 :].reshape(len(hist), -1)
    # Final observed phase has no outgoing sample. Omit the newest cycle.
    prev = lag[:, :-1]
    nxt = lag_next[:, : p * (cycles - 1)].reshape_as(prev)
    phase = torch.arange(z.size(1), device=z.device) % p

    def repeated(a):
        return a.mean(1)[:, phase]

    turn = torch.minimum(prev, -nxt).relu() - torch.minimum(-prev, nxt).relu()
    local = torch.stack(
        [
            step,
            repeated(prev),
            repeated(nxt),
            repeated(turn),
            repeated(turn.abs()),
            (base - flat) / cut,
        ],
        2,
    )
    extra = torch.cat(
        [ext, ((d["raw"] - flat) / cut).unsqueeze(2), d["candidate"].float().unsqueeze(2)], 2
    )
    return base, torch.cat((f, local, extra), 2).clamp(-8, 8)


class TurnGenerator(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.register_buffer("cut", torch.ones(()))
        self.net = nn.Sequential(
            nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 5)
        )
        self.motion = nn.Parameter(torch.tensor([0.0, -1.0, -1.0]))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.15)
            self.net[-1].bias.copy_(torch.tensor([0.3, 0.0, 0.0, -3.0, -0.3]))

    def issue(self, f):
        a = ((f - self.mean) / self.std).clamp(-6, 6)
        if self.mode == "no_ext":
            a = F.pad(a[:, :, :25], (0, a.size(-1) - 25))
        keep, drive, force, hazard, mag = self.net(a).unbind(2)
        retention = 0.92 * keep.sigmoid()
        speed = f[:, :, 19].tanh()
        # The velocity state remembers the incoming trend. Competing forces
        # accumulate until evidence of a reversal releases the pressure.
        if self.mode == "instant":
            inertia = (1 - retention) * speed
            pressure = drive + force * inertia
        else:
            inertia = propagate((1 - retention) * speed, retention)
            pressure = propagate(drive + force * inertia, retention * (1 - hazard.sigmoid()))
        logit = hazard + pressure.abs()
        size = (1 + F.softplus(mag)).clamp_max(6)
        sign = pressure.tanh()
        candidate = self.cut * size * sign
        proposal = candidate * logit.sigmoid()
        return proposal, logit, pressure, size, inertia, candidate

    def forward(self, b, f):
        return b + transport(self.issue(f)[0], self.motion)


def decision_inputs(f, issued, cut):
    v, r, p, size, inertia, candidate = issued
    a = torch.stack(
        [
            r / 3,
            p,
            size - 1,
            inertia,
            f[:, :, 19],
            f[:, :, 20],
            f[:, :, 21],
            f[:, :, 22],
            f[:, :, 23],
            f[:, :, 24],
            f[:, :, -2],
            f[:, :, -1],
            f[:, :, 25:-2].abs().amax(2),
            v / cut,
        ],
        2,
    )
    return a.tanh()


class GeneratedDecoder(nn.Module):
    def __init__(self, clock, head, tilt, model, rule):
        super().__init__()
        self.clock, self.head, self.model, self.rule = clock, head, model, rule
        self.register_buffer("tilt", torch.as_tensor(tilt, dtype=torch.float32))

    def forward(self, d, x, z, gen):
        b, f = features(self.clock, self.head, self.tilt, d, x, z, gen, self.model.cut)
        issued = self.model.issue(f)
        a = decision_inputs(f, issued, self.model.cut)
        # The rule now chooses from the full signed amplitude, not the
        # difference of two preexisting turns.
        return b + transport(issued[-1] * self.rule(a, a).sigmoid(), self.model.motion)


def settle(delta):
    """Remove sustained displacement. A unit pulse sums to zero over four steps."""
    past = F.pad(delta, (3, 0)).unfold(1, 4, 1)
    return delta - past[:, :, :3].mean(-1)


def activation(net, issued, a, rule, bias, local):
    _, r, _, _, _, cand = issued
    if rule is not None:
        r = r + rule(a, a)
    delta = transport(cand * (r + bias).sigmoid(), net.motion)
    return settle(delta) if local else delta


def retained_level(clock, d):
    """Only carry the trailing four-step mean of the slow encoder's turn signal."""
    from .turn_motion import motion_inputs
    from .duration_motion import trailing

    flat, f, u = motion_inputs(dict(d, raw=d["flat"]))
    return trailing(clock.decode(flat, u, clock.issue(f)) - flat, 4)


class LevelTurnDecoder(GeneratedDecoder):
    """One slow encoder, locally settling generated turns, a common calibration."""

    def __init__(self, clock, head, tilt, model, rule, bias):
        super().__init__(clock, head, tilt, model, rule)
        self.register_buffer("bias", torch.as_tensor(bias, dtype=torch.float32))

    def forward(self, d, x, z, gen):
        b, f = features(self.clock, self.head, self.tilt, d, x, z, gen, self.model.cut)
        issued = self.model.issue(f)
        a = decision_inputs(f, issued, self.model.cut)
        delta = activation(self.model, issued, a, self.rule, self.bias, True)
        return b + retained_level(self.clock, d) + delta

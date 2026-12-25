"""Persistent displacement and time-local, zero-sum trajectory changes."""
import torch
from torch import nn
from torch.nn import functional as F
from .turn_dynamics import propagate
from .duration_motion import trailing
from .turn_motion import motion_inputs
from .turn_generation import features, decision_inputs, activation, settle

MODES = ("split", "total", "point", "separate", "no_evidence")
LAGS = (1, 3, 6)


def prepare(clock, head, tilt, net, rule, bias, d, x, z, gen):
    b, f = features(clock, head, tilt, d, x, z, gen, net.cut)
    issued = net.issue(f)
    a = decision_inputs(f, issued, net.cut)
    flow = activation(net, issued, a, rule, bias, False)
    flat, feat, u = motion_inputs(dict(d, raw=d["flat"]))
    prior = clock.decode(flat, u, clock.issue(feat)) - flat
    level = trailing(prior, 4)
    high = prior - level
    cut = net.cut.clamp_min(0.01)
    gap = (d["raw"] - flat) / cut
    dx = b.diff(dim=1, prepend=d["tail"][:, -1:]) / cut
    past = F.pad(dx[:, :-1], (1, 0))
    lead = torch.arange(b.size(1), device=b.device, dtype=b.dtype)[None, :]
    age = (lead / gen.period).expand_as(b)
    hist = x[:, :, 0]
    recent = hist[:, -gen.period :].mean(1, keepdim=True)
    trend = (recent - hist[:, -2 * gen.period : -gen.period].mean(1, keepdim=True)) / cut
    # Absolute future targets or future-horizon averages never enter the decoder.
    slow = [
        level / cut,
        (b - flat) / cut,
        (b - recent) / cut,
        trend.expand_as(b),
        trailing(dx, 4),
        (flat - d["reference"]) / cut,
        age,
        d["width"] / cut,
    ]
    fast = [high / cut, dx, past, dx - past, f[:, :, 20], f[:, :, 21], f[:, :, 22], f[:, :, 23]]
    evidence = [
        gap,
        d["candidate"].float(),
        f[:, :, 25:-2].abs().amax(2),
        flow / cut,
        issued[1] / 3,
        issued[2],
        issued[4],
        rule(a, a),
    ]
    inp = torch.stack(slow + fast + evidence, -1).tanh()
    return b, level, high, flow, inp


def redistribute(amount):
    # Positive now, returned at a learned mixture of lags. Each impulse has
    # zero net displacement when all delayed entries are observed.
    n = amount.size(1)
    return sum(q - F.pad(q, (lag, 0))[:, :n] for q, lag in zip(amount.unbind(-1), LAGS))


class Evolution(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        assert mode in MODES
        self.encoder = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 7))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def parts(self, level, high, flow, inp, cut):
        if self.mode == "no_evidence":
            inp = F.pad(inp[:, :, :16], (0, 8))
            flow = torch.zeros_like(flow)
        w = self.encoder(inp)
        shift, rate, gain, old, novel, effect, lag = w.unbind(-1)
        target = 0.16 * cut * shift.tanh() + 0.45 * level * gain.tanh()
        # Bounded stable relaxation of the persistent correction.
        retention = 0.55 + 0.42 * rate.sigmoid()
        impulse = high * (0.5 + old.tanh()) + flow * novel.sigmoid() + 0.18 * cut * effect.tanh()
        weights = torch.stack((-lag, lag * 0, lag), -1).softmax(-1)
        if self.mode == "point":
            return level + target * (1.75 - retention), impulse * (1 + 0.3 * lag.tanh())
        slow = propagate((1 - retention) * target, retention)
        fast = redistribute(impulse[..., None] * weights)
        return level + slow, fast

    def forward(self, b, level, high, flow, inp, cut):
        l, s = self.parts(level, high, flow, inp, cut)
        return b + l + s


class LevelShapeDecoder(nn.Module):
    def __init__(self, clock, head, tilt, model, rule, bias, evolution, update="split"):
        super().__init__()
        if update not in ("split", "support", "toward", "away"):
            raise ValueError(f"Unknown level update {update}")
        self.update = update
        self.clock, self.head, self.model, self.rule, self.evolution = (
            clock,
            head,
            model,
            rule,
            evolution,
        )
        self.register_buffer("tilt", torch.as_tensor(tilt, dtype=torch.float32))
        self.register_buffer("bias", torch.as_tensor(bias, dtype=torch.float32))

    def forward(self, d, x, z, gen):
        values = prepare(
            self.clock, self.head, self.tilt, self.model, self.rule, self.bias, d, x, z, gen
        )
        if self.update == "split":
            return self.evolution(*values, self.model.cut)
        b, l, h, flow, inp = values
        level, shape = self.evolution.parts(l, h, flow, inp, self.model.cut)
        recent = x[:, -gen.period :, 0].mean(1, keepdim=True)
        edits = supported_delta(b, l, level - l, recent, self.model.cut)
        return b + l + shape + edits[("support", "toward", "away").index(self.update)]


def displacement_support(base, prior, recent, cut):
    # Signed, persistent departure from the last observed cycle. Zero padding
    # means support builds up gradually at the forecast origin.
    v = base + prior - recent
    center = trailing(v, 4)
    support = center.abs() / (trailing(v.abs(), 4) + cut)
    return center, support.clamp(0, 1)


def supported_delta(base, prior, delta, recent, cut):
    center, weight = displacement_support(base, prior, recent, cut)
    return (
        delta * weight,
        delta * weight * (delta * center < 0),
        delta * weight * (delta * center > 0),
    )

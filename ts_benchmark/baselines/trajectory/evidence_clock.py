"""Finite evidence accumulation for each onset and each exogenous channel."""
import torch
from torch import nn
from torch.nn import functional as F
from .motion_transition import inputs as motion_inputs
from .duration_motion import DurationMotion, trailing

MODES = ("constant", "channel", "exo_clock", "state_clock")
FOLLOW = ("two_step", "hold_exo", "hold_state")
WINDOW = 6


def evidence(x, z, scale):
    # Onset t uses positions [t-3,t-1] as its reference. Support at age j
    # is only used at t+j. A return to that range cancels pending evidence.
    n = z.size(1)
    hist = x[:, :, 1:]
    raw = torch.cat([hist[:, -3:], z], 1)
    pre = raw[:, :-1].unfold(1, 3, 1)
    edge = pre[..., 2]
    sign = (z - edge).sign()
    boundary = torch.where(sign > 0, pre.amax(-1), pre.amin(-1))
    size = (z - edge).abs().clamp_min(0.1 * scale)
    post = F.pad(z, (0, 0, 0, WINDOW - 1)).unfold(1, WINDOW, 1)
    valid = torch.arange(n, device=z.device)[:, None] + torch.arange(WINDOW, device=z.device) < n
    margin = sign[..., None] * (post - boundary[..., None]) / size[..., None]
    support = (margin.clamp(0.0, 1.0) * valid[None, :, None, :]).cummin(-1).values
    # Historical target/exogenous association, never forecast targets.
    delta = x.diff(dim=1)
    center = delta - delta.mean(1, keepdim=True)
    norm = F.normalize(center, dim=1, eps=1e-6)
    corr = (norm[:, :, :1] * norm[:, :, 1:]).sum(1, keepdim=True)
    variation = (pre.amax(-1) - pre.amin(-1)) / scale
    return support, variation, corr


def inputs(d, x, z, gen):
    return (*motion_inputs(d, x, z, gen), *evidence(x, z, gen.usual))


def release(support, threshold, earliest=1):
    # Continuous first-crossing mass. With a constant threshold, stronger
    # sustained support reaches the budget sooner. Unreleased mass can expire.
    acc = support.cumsum(-1)
    b = threshold.unsqueeze(-1)
    start = torch.sigmoid(-4 * b)
    fraction = (torch.sigmoid(4 * (acc - b)) - start) / (1 - start)
    if earliest == 2:
        # Recheck the original proposal when its second observation arrives.
        # Discard the pending mass on a return to the pre-onset range.
        fraction = torch.cat((torch.zeros_like(fraction[..., :1]), fraction[..., 1:]), dim=-1)
    return fraction.diff(dim=-1, prepend=torch.zeros_like(support[..., :1])) * support


def apply_mass(proposal, mass):
    # Each column represents a different age. Shift it to the date of release.
    amount = (proposal.unsqueeze(-1) * mass).sum(2)
    h = proposal.size(1)
    total = sum(F.pad(amount[:, :, k], (k, 0))[:, :h] for k in range(WINDOW))
    return trailing(total, 8)


class EvidenceClock(DurationMotion):
    def __init__(self, channels, mode):
        super().__init__(channels, "direct")
        assert mode in (*MODES, *FOLLOW)
        self.variant = mode
        mode = dict(two_step="constant", hold_exo="exo_clock", hold_state="state_clock").get(
            mode, mode
        )
        self.rule = mode
        self.clock = nn.ParameterDict()
        if mode != "constant":
            self.clock["bias"] = nn.Parameter(torch.zeros(channels))
        if mode in ("exo_clock", "state_clock"):
            self.clock["weight"] = nn.Parameter(torch.zeros(8, channels))

    def threshold(self, ext, target, support, variation, corr):
        step, innov = ext.chunk(2, 2)
        if self.rule == "constant":
            return torch.full_like(step, 2.5)
        bias = self.clock["bias"]
        if self.rule in ("exo_clock", "state_clock"):
            shared = [step.abs().tanh(), innov.abs().tanh(), variation.tanh(), support[..., 0]]
            if self.rule == "state_clock":
                sign = step.sign()
                extra = [sign * target[:, :, j : j + 1].tanh() for j in (1, 2, 3)]
                extra.append(corr.expand_as(step))
            else:
                extra = [
                    step.tanh(),
                    innov.tanh(),
                    (step - innov).abs().tanh(),
                    step.abs().mean(2, keepdim=True).tanh().expand_as(step),
                ]
            bias = bias + sum(w * v for w, v in zip(self.clock["weight"], shared + extra))
        return (2.5 + 2.0 * bias.tanh()).expand_as(step)

    def details(self, base, feat, unit, ext, target, support, variation, corr):
        pred, _, _, issued, proposal = super().parts(base, feat, unit, ext, target, None)
        theta = self.threshold(ext, target, support, variation, corr)
        if self.variant == "two_step":
            mass = torch.zeros_like(support)
            mass[..., 1] = support[..., 1]
            theta = torch.full_like(theta, 2.0)
        else:
            mass = release(support, theta, 2 if self.variant in FOLLOW else 1)
        return pred, issued, proposal, theta, mass

    def rollout(self, *args):
        pred, issued, proposal, theta, mass = self.details(*args)
        return pred + apply_mass(proposal, mass), issued

    def forward(self, d, x, z, gen):
        return self.rollout(*inputs(d, x, z, gen))[0]

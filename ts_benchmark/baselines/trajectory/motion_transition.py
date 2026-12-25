"""One forecast decoder with instantaneous and delayed signed exogenous drive."""
import torch
from torch import nn
from torch.nn import functional as F
from .turn_motion import TurnMotion, align, motion_inputs

MODES = ("instant", "independent", "conditioned", "coupled")


def inputs(d, x, z, gen):
    base, feat, unit = motion_inputs(d)
    hist = x[:, :, 1:]
    step = z.diff(dim=1, prepend=hist[:, -1:])
    season = hist[:, -gen.period - 1 :].diff(dim=1)[
        :, torch.arange(z.size(1), device=z.device) % gen.period
    ]
    innovation = (step - gen.seasonal_coef * season) / gen.usual
    ext = torch.cat([step / gen.usual, innovation], 2).clamp(-5.0, 5.0)
    # Target state up to t-1, including the last observed step at forecast origin.
    past = torch.cat([d["tail"], base], 1)
    last = past[:, 6:-1]
    speed = (last - past[:, 5:-2]) / unit
    accel = speed - (past[:, 5:-2] - past[:, 4:-3]) / unit
    trend = (last - past[:, 3:-4]) / (3 * unit)
    level = last - d["tail"][:, -1:]
    target = torch.stack([last, speed, accel, trend, level], 2).clamp(-5.0, 5.0)
    return base, feat, unit, ext, target


def scan(matrix, bias):
    """Inclusive composition of affine 2-state maps in O(log horizon) depth."""
    m = matrix
    b = bias.unsqueeze(-1)
    stride = 1
    while stride < b.size(1):
        late = m[:, stride:]
        b = torch.cat((b[:, :stride], b[:, stride:] + late @ b[:, :-stride]), 1)
        m = torch.cat((m[:, :stride], late @ m[:, :-stride]), 1)
        stride *= 2
    return b.squeeze(-1)


class MotionTransition(TurnMotion):
    def __init__(self, channels, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        n = 2 * channels
        self.response = nn.Sequential(nn.Linear(n + 8, 16), nn.SiLU(), nn.Linear(16, n + 2))
        with torch.no_grad():
            self.response[-1].weight.mul_(0.1)
            self.response[-1].bias.zero_()
            self.response[-1].bias[-1] = 1.0

    def parameters_at(self, ext, target, issued):
        prob, sign, mag = issued
        # State conditioning uses only previously issued turn information.
        p = align(prob.sigmoid())
        signed = align(prob.sigmoid() * torch.tanh(0.5 * sign))
        strength = align(prob.sigmoid() * torch.tanh(0.5 * sign) * mag)
        old = F.pad(torch.stack((p, signed, strength), 2)[:, :-1], (0, 0, 1, 0))
        ctx = torch.cat((target, old * 5.0), 2)
        if self.mode == "independent":
            # Same input width and parameter budget, but no target state in G.
            a = ext.mean(2)
            s = ext.abs().mean(2)
            b = ext.amax(2)
            c = ext.amin(2)
            ctx = torch.stack((a, s, b, c, a.tanh(), s.tanh(), b.tanh(), c.tanh()), 2)
        pars = self.response(torch.cat((ext, ctx), 2))
        gains = pars[:, :, :-2].tanh()
        drive = 0.35 * (gains * ext).sum(2) / (ext.size(2) ** 0.5)
        delay = pars[:, :, -2].sigmoid()
        retain = 0.90 * pars[:, :, -1].sigmoid()
        return strength, drive, delay, retain

    def transitions(self, unit, issued, ext, target):
        strength, drive, d, r = self.parameters_at(ext, target, issued)
        gain, release, carry = self.motion.unbind()
        turn = (
            2
            * gain.sigmoid()
            * unit
            * (strength - release.sigmoid() * F.pad(strength[:, :-1], (1, 0)))
        )
        c = (0.85 * carry.sigmoid()).expand_as(r)
        # q is displacement from the common base, m is pending exogenous response.
        # Each step releases (1-r) of m. Coupling adds a restoring term from q.
        # The absolute column sums of the transition matrix are bounded by one.
        if self.mode == "instant":
            d = d * 0
        k = 0.5 * (1 - c) * d if self.mode == "coupled" else torch.zeros_like(c)
        mat = torch.stack((c, 1 - r, -k, r), 2).reshape(*r.shape, 2, 2)
        impulse = drive * unit
        bias = torch.stack((turn + (1 - d) * impulse, d * impulse), 2)
        return mat, bias

    def rollout(self, base, feat, unit, ext, target):
        issued = self.issue(feat)
        mat, bias = self.transitions(unit, issued, ext, target)
        latent = scan(mat, bias)
        return base + latent[:, :, 0], issued

    def forward(self, d, x, z, gen):
        return self.rollout(*inputs(d, x, z, gen))[0]

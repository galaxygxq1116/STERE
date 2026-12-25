"""One signed exogenous response with separate local and sustained effects."""
import torch
from torch import nn
from torch.nn import functional as F
from .motion_transition import inputs as motion_inputs
from .turn_motion import TurnMotion, align

MODES = ("direct", "transient", "delayed", "confirmed")
SLOW = ("slow", "slow_confirmed")


def evidence(history, z, scale):
    """At t, compare the last three levels with the three preceding the onset.
    The first possible confirmation is lead 3. Only forecast onsets qualify.
    """
    if z.size(1) < 3:
        return torch.zeros_like(z)
    raw = torch.cat((history[:, -3:], z), 1)
    frames = raw.unfold(1, 6, 1)
    pre, post = frames[..., :3], frames[..., 3:]
    margin = torch.maximum(post.amin(-1) - pre.amax(-1), pre.amin(-1) - post.amax(-1))
    onset = (post[..., 0] - pre[..., -1]).abs()
    w = (margin / onset.clamp_min(0.1 * scale)).clamp(0.0, 1.0)
    return F.pad(w, (0, 0, 2, 0))


def inputs(d, x, z, gen):
    base, feat, unit, ext, target = motion_inputs(d, x, z, gen)
    return base, feat, unit, ext, target, evidence(x[:, :, 1:], z, gen.usual)


def trailing(v, size):
    return F.avg_pool1d(F.pad(v.unsqueeze(1), (size - 1, 0)), size, 1).squeeze(1)


def components(proposal, weight, mode):
    total = proposal.sum(2)
    local = total if mode == "direct" else total - trailing(total, 4)
    level = torch.zeros_like(total)
    if mode in SLOW:
        local = torch.zeros_like(total)
    if mode in ("delayed", "confirmed", *SLOW):
        past = F.pad(proposal, (0, 0, 2, 0))[:, : total.size(1)]
        if mode in ("confirmed", "slow_confirmed"):
            past = past * weight
        level = trailing(past.sum(2), 8)
    return local, level


class DurationMotion(TurnMotion):
    def __init__(self, channels, mode):
        super().__init__()
        assert mode in (*MODES, *SLOW)
        self.mode = mode
        n = 2 * channels
        self.response = nn.Sequential(nn.Linear(n + 8, 16), nn.SiLU(), nn.Linear(16, n))
        # Recover the common time+direction initialization exactly.
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def parts(self, base, feat, unit, ext, target, weight):
        issued = self.issue(feat)
        pred = self.decode(base, unit, issued)
        p, s, a = issued
        risk = p.sigmoid()
        signed = risk * torch.tanh(0.5 * s)
        info = torch.stack([align(v) for v in (risk, signed, signed * a)], 2)
        old = F.pad(info[:, :-1], (0, 0, 1, 0))
        gains = self.response(torch.cat((ext, target, 5 * old), 2)).tanh()
        raw, innovation = (gains * ext.tanh()).chunk(2, dim=2)
        proposal = 0.35 * unit.unsqueeze(-1) * (raw + innovation) / (ext.size(2) ** 0.5)
        local, level = components(proposal, weight, self.mode)
        return pred, local, level, issued, proposal

    def rollout(self, *args):
        pred, local, level, issued, _ = self.parts(*args)
        return pred + local + level, issued

    def forward(self, d, x, z, gen):
        return self.rollout(*inputs(d, x, z, gen))[0]

"""Re-estimate the signed slow displacement inside the evidence-clock decoder."""
import torch
from torch import nn
from torch.nn import functional as F
from .evidence_clock import inputs
from .duration_motion import trailing
from .release_value import release_history

MODES = ("joint", "product", "separate", "level_safe")


def context(clock, args):
    _, _, unit, ext, target, *_ = args
    ref, _, proposal, _, mass = clock.details(*args)
    r = release_history(proposal, mass).sum(-1)
    flow = trailing(r.sum(2), 8)
    # A common envelope for every arm. No current or recent release => no change.
    budget = 2 * trailing(r.abs().sum(2), 8)
    rc = F.avg_pool1d(F.pad(r.transpose(1, 2), (7, 0)), 8, 1).transpose(1, 2)
    scale = unit.unsqueeze(-1).clamp_min(1e-6)
    history = (6 * rc / scale).tanh()
    f = torch.cat(
        [
            history,
            history.abs(),
            (6 * r / scale).tanh(),
            ext.tanh(),
            target.tanh(),
            (flow / budget.clamp_min(1e-7)).unsqueeze(-1),
            (budget.unsqueeze(-1) / scale).tanh(),
            ((ref - args[0]).unsqueeze(-1) / scale).tanh(),
        ],
        -1,
    )
    return ref, flow, budget, f


class SignedResponse(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.net = nn.Sequential(nn.Linear(5 * channels + 8, 16), nn.SiLU(), nn.Linear(16, 2))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            self.net[-1].bias.zero_()

    def forward(self, f):
        d, a = self.net(f).unbind(-1)
        signed = ((d + a) * (0.5**0.5)).tanh() if self.mode == "joint" else d.tanh() * a.sigmoid()
        return signed, d, a.sigmoid()


class ResponseDecoder(nn.Module):
    def __init__(self, clock, head, alpha):
        super().__init__()
        self.clock, self.head, self.alpha = clock, head, alpha

    def forward(self, d, x, z, gen):
        ref, flow, budget, f = context(self.clock, inputs(d, x, z, gen))
        return ref + flow + self.alpha * (budget * self.head(f)[0] - flow)


def retain_direction(flow, budget, head, f):
    """Use the old orientation and the new confidence-adjusted magnitude."""
    return flow.sign() * budget * head(f)[0].abs()


class RetainDecoder(ResponseDecoder):
    def forward(self, d, x, z, gen):
        ref, flow, budget, f = context(self.clock, inputs(d, x, z, gen))
        return ref + retain_direction(flow, budget, self.head, f)

"""Finite memory for covariate surprises with state-dependent release times."""
import torch
from torch import nn
from torch.nn import functional as F
from .conditional_utility import CandidateChanges, Utility, ConditionalForecast

# Entries 3/4 withhold an excess jump until age 2/4; entries 5/6 are controls.
BANK = {"timed": (0, 1, 2, 3, 4), "flat": (0, 1, 2, 5, 6), "exo_timed": (0, 1, 2, 3, 4)}


class ReleaseValue(Utility):
    def __init__(self, channels, use_state=True):
        super().__init__(channels, use_state)
        self.net[-1] = nn.Linear(16, 4)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)


class Memory(CandidateChanges):
    def __init__(self, training, period):
        super().__init__(training, period)
        width = min(period, 12)
        ages = torch.arange(width)
        envelope = 1 - (ages.float() / width).square()
        delayed = torch.stack([(ages < d).float() for d in (2, 4)])
        uniform = ((delayed @ envelope) / envelope[:6].sum())[:, None] * (ages < 6)
        curves = torch.cat(
            [torch.tensor([0.0, 0.5, 1.0])[:, None].expand(-1, width), delayed, uniform]
        )
        torch.testing.assert_close((curves[3:5] @ envelope), (curves[5:] @ envelope))
        self.register_buffer("curves", curves)

    def amend(self, z, last, displacement, idx, action):
        # 'last' indexes the latest jump in each channel. Another jump cancels
        # the old memory. Recovery never needs to know when the next one occurs.
        codes = torch.zeros_like(last)
        codes[tuple(idx.T)] = action
        active = F.pad(codes, (0, 0, 1, 0)).gather(1, last)
        age = torch.arange(1, z.size(1) + 1, device=z.device)[None, :, None] - last
        return z - displacement * self.curves[active, age.clamp_max(self.curves.size(1) - 1)]


class TimedForecast(ConditionalForecast):
    def __init__(self, core, candidates, scorer, margin, bank="timed"):
        super().__init__(core, candidates, scorer, margin)
        self.register_buffer("mapping", torch.tensor(BANK[bank], device=candidates.curves.device))

    def forward(self, x, z):
        raw = self.core(x, z, evidence="raw")[0][:, :, 0]
        active, last, offset = self.candidates(x, z)
        idx = active.nonzero()
        action = self.scorer.choose(self.candidates.features(x, z, raw, idx), self.margin)
        revised = self.candidates.amend(z, last, offset, idx, self.mapping[action])
        return self.core(x, revised, evidence="raw")[0]

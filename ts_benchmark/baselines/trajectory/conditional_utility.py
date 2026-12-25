"""Estimate the predictive value of admitting a covariate innovation."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ts_benchmark.baselines.trajectory.exogenous_displacement import DisplacementMonitor


class CandidateChanges(DisplacementMonitor):
    """Causal candidate onsets and finite, reversible displacements."""

    def __init__(self, training, period):
        super().__init__(training, period)
        q = np.quantile(np.abs(np.diff(training, axis=0)), 0.975, axis=0)
        self.register_buffer("usual", torch.tensor(q.clip(min=0.02), dtype=torch.float32))

    def forward(self, x, z):
        history = x[:, :, 1:]
        p = self.period
        steps = torch.arange(z.shape[1], device=z.device)
        t = steps[None, :, None]
        d = z.diff(dim=1, prepend=history[:, -1:])
        seasonal = history[:, -p - 1 :].diff(dim=1)[:, steps % p]
        excess = d - self.seasonal_coef * seasonal
        jump = d.abs() > self.usual
        last = torch.where(jump, t + 1, 0).cummax(1).values
        prior = F.pad(last[:, :-1], (0, 0, 1, 0))
        before = excess.gather(1, (prior - 1).clamp_min(0))
        width = min(12, p)
        release = (
            (prior > 0) & (t + 1 - prior <= width) & ((excess + before).abs() <= 0.5 * before.abs())
        )
        eligible = jump & ~release & (excess.abs() > 1e-5)
        offset = torch.where(eligible, excess, 0.0)
        age = (t + 1 - last).float() / width
        displacement = F.pad(offset, (0, 0, 1, 0)).gather(1, last) * (1 - age.square()).clamp_min(
            0.0
        )
        return eligible, last, displacement

    def features(self, x, z, raw, indices):
        # Only the target history and the unmodified trajectory strictly
        # BEFORE each onset are used to describe the evolving target state.
        b, t, c = indices.unbind(1)
        p = self.period
        lag = torch.cat([x[:, -p - 1 :, 1:], z], 1)
        after = lag[b, t + p + 1, c]
        pre = lag[b, t + p, c]
        delta = after - pre
        before = pre - lag[b, t + p - 1, c]
        seasonal = lag[b, t + 1, c] - lag[b, t, c]
        cut = self.usual[c]
        ratio = delta / cut
        sync = (lag[b, t + p + 1] - lag[b, t + p]).abs() / self.usual
        peers = (sync.clamp_max(4).sum(-1) - ratio.abs().clamp_max(4)) / max(1, z.shape[-1] - 1)
        exo = torch.stack(
            [
                after,
                pre,
                delta,
                delta.abs(),
                ratio,
                ratio.abs(),
                delta.abs() / self.threshold[c].clamp_min(0.02),
                seasonal / cut,
                (delta - seasonal) / cut,
                before / cut,
                before * delta / cut.square(),
                peers,
                after.abs(),
                pre.abs(),
                delta * after,
                t.float().log1p() / 5,
            ],
            1,
        ).clamp(-8, 8)
        y = torch.cat([x[:, -p:, 0], raw], 1)
        v = y[b, p + t - 1]
        short = v - y[b, p + t - 2]
        long = (v - y[b, p + t - 4]) / 3
        width = x[:, -3 * p :, 0].std(dim=1, unbiased=False).clamp_min(0.15)[b]
        center = x[:, -p:, 0].mean(1)[b]
        state = torch.stack(
            [
                v,
                (v - center) / width,
                short / width,
                long / width,
                (short - long) / width,
                (v - y[b, t]) / width,
                ratio * short / width,
                ratio * long / width,
            ],
            1,
        ).clamp(-8, 8)
        return exo, state, c

    @staticmethod
    def apply_action(z, last, displacement, indices, action):
        suppress = torch.zeros_like(z)
        suppress[tuple(indices.T)] = action.float() * 0.5
        return z - displacement * F.pad(suppress, (0, 0, 1, 0)).gather(1, last)


class Utility(nn.Module):
    def __init__(self, channels, use_state):
        super().__init__()
        self.use_state = use_state
        self.channel = nn.Embedding(channels, 4)
        self.net = nn.Sequential(
            nn.Linear(28, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2)
        )
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)

    def forward(self, exo, state, channel):
        # Same parameter count. The control receives only deterministic
        # transforms of the covariates in place of the eight state features.
        if not self.use_state:
            state = exo[:, :8].tanh()
        return self.net(torch.cat([exo, state, self.channel(channel)], 1))

    def choose(self, features, margin):
        gain = self(*features)
        return F.pad(gain - margin, (1, 0)).argmax(1)


class ConditionalForecast(nn.Module):
    def __init__(self, core, candidates, scorer, margin):
        super().__init__()
        self.core = core
        self.candidates = candidates
        self.scorer = scorer
        self.margin = margin

    def forward(self, x, z):
        raw = self.core(x, z, evidence="raw")[0][:, :, 0]
        active, last, offset = self.candidates(x, z)
        idx = active.nonzero()
        features = self.candidates.features(x, z, raw, idx)
        action = self.scorer.choose(features, self.margin)
        amended = self.candidates.apply_action(z, last, offset, idx, action)
        return self.core(x, amended, evidence="raw")[0]

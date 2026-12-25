"""Selective updates to the level of a single trajectory model."""
import torch
from torch import nn
from torch.nn import functional as F
from ts_benchmark.baselines.trajectory.causal_level_shape import trailing
from ts_benchmark.baselines.trajectory.exogenous_displacement import DisplacementMonitor


class JumpState(nn.Module):
    """Learn how much of a candidate displacement to reject at its onset."""

    def __init__(self, values, period):
        super().__init__()
        self.monitor = DisplacementMonitor(values, period)
        self.onset = nn.Sequential(nn.Linear(9, 20), nn.SiLU(), nn.Linear(20, 1))

    def features(self, pre, post, lag, previous):
        cutoff = self.monitor.threshold.clamp_min(0.02)
        dx = post - pre
        size = dx.abs() / cutoff
        peer = (size.clamp_max(3).sum(-1, keepdim=True) - size.clamp_max(3)) / max(
            1, dx.shape[-1] - 1
        )
        return torch.stack(
            [
                size,
                dx.abs(),
                pre.abs(),
                post.abs(),
                dx * post,
                (dx - lag).abs() / cutoff,
                previous.abs() / cutoff,
                dx * previous / cutoff.square(),
                peer,
            ],
            -1,
        ).clamp(-8, 8)

    def forward(self, x, z):
        history = x[:, :, 1:]
        hard = self.monitor(history, z)
        d = z.diff(dim=1, prepend=history[:, -1:])
        pre = torch.cat([history[:, -1:], z[:, :-1]], 1)
        previous = torch.cat([history[:, -1:] - history[:, -2:-1], d[:, :-1]], 1)
        p = self.monitor.period
        lag = torch.cat([history[:, -p - 1 :].diff(dim=1), d], 1)[:, : z.shape[1]]
        prob = self.onset(self.features(pre, z, lag, previous)).squeeze(-1).sigmoid()
        t = torch.arange(1, z.shape[1] + 1, device=z.device)[None, :, None]
        at = torch.where(d.abs() > self.monitor.threshold, t, 0).cummax(1).values
        suspicion = F.pad(prob, (0, 0, 1, 0)).gather(1, at)
        return z + suspicion * (hard - z), hard


class SelectiveLevel(nn.Module):
    """Estimate conditional signed displacement quantiles of the level state.

    The anchor is additive. Its required displacement is the target minus
    anchor and trend. Future target values are only used as training labels.
    """

    def __init__(self, core, values, period):
        super().__init__()
        self.core = core.requires_grad_(False)
        self.period = period
        self.jump = JumpState(values, period)
        self.displacement = nn.Sequential(
            nn.Linear(15 + 3 * values.shape[-1], 40),
            nn.SiLU(),
            nn.Linear(40, 24),
            nn.SiLU(),
            nn.Linear(24, 3),
        )
        nn.init.zeros_(self.displacement[-1].weight)
        with torch.no_grad():
            self.displacement[-1].bias.copy_(torch.tensor([0.0, -2.8, -2.8]))

    def features(self, x, z, *, return_reference=False):
        p = self.period
        out, _, _, reference, (anchor, velocity) = self.core(x, z)
        point = out[:, :, 0]
        y = x[:, :, 0]
        last = y[:, -1:]
        recent = y[:, -p:].mean(1, keepdim=True)
        older = y[:, -3 * p : -p].mean(1, keepdim=True)
        width = y[:, -3 * p :].std(1, keepdim=True, unbiased=False).clamp_min(0.15)
        lead = torch.arange(z.shape[1], device=z.device, dtype=z.dtype)[None, :]
        phase = y[:, -p:][:, lead[0].long() % p]
        local = trailing(x[:, :, :1], point[:, :, None], p)[:, :, 0]
        slope = last - y[:, -4:-3]
        site = (
            point,
            anchor,
            velocity,
            velocity / width,
            point - last,
            point - recent,
            point - phase,
            point - local,
            local - recent,
            last - recent,
            recent - older,
            slope,
            slope / width,
            width,
            lead.log1p() / 5,
        )
        endogenous = torch.stack(torch.broadcast_tensors(*site), -1)
        exog = x[:, :, 1:]
        mean = exog[:, -p:].mean(1, keepdim=True)
        sd = exog[:, -3 * p :].std(1, keepdim=True, unbiased=False).clamp_min(0.15)
        change = (z - reference) / sd
        sustained = (trailing(exog, z, p) - mean) / sd
        output = point, torch.cat([endogenous, z, change, sustained], -1).clamp(-6, 6)
        return (*output, reference) if return_reference else output

    def quantiles(self, features):
        center, dl, du = self.displacement(features).unbind(-1)
        return torch.stack([center - F.softplus(dl), center, center + F.softplus(du)], -1)

    @staticmethod
    def updates(q):
        low, median, high = q.unbind(-1)
        # The closest signed displacement to zero in the conditional band.
        return median, F.relu(low) - F.relu(-high)

    def forward(self, x, z, policy="select", evidence="learned"):
        if evidence != "raw":
            soft, hard = self.jump(x, z)
            z = {"learned": soft, "hard": hard}[evidence]
        point, features = self.features(x, z)
        median, select = self.updates(self.quantiles(features))
        delta = {"off": 0.0, "median": median, "select": select}[policy]
        return (point + delta).unsqueeze(-1), median, select

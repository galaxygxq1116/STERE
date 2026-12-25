"""Continuous per-variable retention inside the single trajectory encoder."""
import torch
from torch import nn
from torch.nn import functional as F
from ts_benchmark.baselines.trajectory.scale_dynamics import ScaleDynamics


class ContinuousMemory(ScaleDynamics):
    """Learn how much historical context survives each successive observation.

    The rate at s discounts all observations strictly before s. The most
    recent observation always has weight 1. The network is fit jointly with
    the forecast and uses no future data to construct the memory.
    """

    def __init__(self, *, memory_mode, **config):
        super().__init__(instant=True, **config)
        if memory_mode not in ("static", "shared", "variable"):
            raise ValueError(memory_mode)
        self.memory_mode = memory_mode
        # Seven days for hourly ResponseBench histories (168/336) and three-hourly (224).
        self.unit = {720: 168, 180: 60, 224: 56, 336: 168, 168: 168}[config["history"]]
        self.channel_rate = nn.Parameter(torch.full((config["series"],), -0.4))
        if memory_mode != "static":
            self.hazard = nn.Sequential(nn.Linear(10, 16), nn.SiLU(), nn.Linear(16, 1, bias=False))
            nn.init.zeros_(self.hazard[-1].weight)

    def retention(self, x):
        b, t, c = x.shape
        logits = self.channel_rate[None, None].expand(b, t, c)
        if self.memory_mode != "static":
            # Use only a trailing period as the reference for regime mismatch.
            recent = x[:, -self.backbone.period :]
            width = recent.std(1, unbiased=False, keepdim=True).clamp_min(0.15)
            level = ((x - recent.mean(1, keepdim=True)) / width).clamp(-6, 6)
            change = level.diff(dim=1, prepend=level[:, :1])
            y = level[:, :, :1].expand_as(level)
            dy = change[:, :, :1].expand_as(change)
            age = (
                torch.arange(t - 1, -1, -1, device=x.device, dtype=x.dtype)[None, :, None]
                / self.unit
            )
            features = torch.stack(
                (
                    level,
                    level.abs(),
                    change,
                    change.abs(),
                    y,
                    dy,
                    (level * y).clamp(-6, 6),
                    (change * dy).clamp(-6, 6),
                    age.expand_as(level),
                    x.clamp(-6, 6),
                ),
                dim=-1,
            )
            logits = logits + self.hazard(features).squeeze(-1)
            if self.memory_mode == "shared":
                logits = logits.mean(-1, keepdim=True).expand_as(logits)
        rates = F.softplus(logits) / self.unit
        integral = F.pad(rates[:, 1:].flip(1).cumsum(1).flip(1), (0, 0, 0, 1))
        return torch.exp(-integral)

    def initialize_weighted(self, x, weights, horizon):
        b, t, c = x.shape
        net = self.backbone
        if weights.shape != x.shape or not net.period <= t <= net.history_projection.in_features:
            raise ValueError("Invalid memory shape or history length")
        if not 1 <= horizon <= self.horizon:
            raise ValueError("Invalid forecast horizon")
        den = weights.sum(1, keepdim=True).clamp_min(1e-6)
        mean = (weights * x).sum(1, keepdim=True) / den
        centered = x - mean
        variance = (weights * centered.square()).sum(1, keepdim=True) / den
        scale = variance.clamp_min(0.15**2).sqrt()
        normalized = (centered / scale).clamp(-12, 12)
        projection = F.pad(
            (normalized * weights).transpose(1, 2), (net.history_projection.in_features - t, 0)
        )
        small_scale = variance.clamp_min(0.05**2).sqrt()
        relative = (centered / small_scale).clamp(-10, 10)
        tail = [
            (relative[:, -k:] * weights[:, -k:]).sum(1) / weights[:, -k:].sum(1).clamp_min(1e-6)
            for k in (1, 3, 6, 12, 24)
        ]
        slope = (relative[:, -1] - relative[:, -7]) * weights[:, -7]
        summary = torch.cat([mean[:, 0], small_scale[:, 0].log(), *tail, slope], -1).clamp(-10, 10)
        p = net.period
        cycles = min(t // p, 7)
        span = cycles * p
        w = weights[:, -span:].reshape(b, cycles, p, c)
        phases = normalized[:, -span:].reshape(b, cycles, p, c)
        average = (phases * w).sum(1) / w.sum(1).clamp_min(1e-6)
        leads = torch.arange(horizon, device=x.device)
        seasonal = average[:, leads % p]

        # A weakly retained lag falls back to the retained seasonal average.
        def lag(size):
            idx = leads % size
            raw = normalized[:, -size:][:, idx]
            kept = weights[:, -size:][:, idx]
            return kept * raw + (1 - kept) * seasonal

        phases = torch.stack((lag(p), seasonal, lag(span)), dim=-1)
        base, context, season = net._assemble(x, mean, scale, projection, summary, phases, horizon)
        return (*base, context, season, x[:, -1:, 0])

    def initialize(self, history, *, horizon=None):
        return self.initialize_weighted(
            history, self.retention(history), self.horizon if horizon is None else horizon
        )

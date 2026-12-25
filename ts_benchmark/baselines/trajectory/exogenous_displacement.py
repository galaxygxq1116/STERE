"""Causal, channel-wise monitoring of implausible input displacements."""
import numpy as np
import torch
from torch import nn


class DisplacementMonitor(nn.Module):
    """Keep a short-lived bias estimate after an extreme jump.

    A similar jump in the opposite direction ends the displacement. Decay
    releases a persistent change even without a return jump. All thresholds
    and seasonal regressions are estimated on past training data only.
    """

    def __init__(self, training_exog, period):
        super().__init__()
        self.period = period
        delta = np.diff(np.asarray(training_exog, dtype=np.float64), axis=0)
        threshold = np.maximum(np.quantile(np.abs(delta), 0.999, axis=0), 1e-4)
        lag = delta[:-period]
        coef = (delta[period:] * lag).sum(0) / (np.square(lag).sum(0) + 1e-6)
        self.register_buffer("seasonal_coef", torch.tensor(coef.clip(0, 1), dtype=torch.float32))
        self.register_buffer("threshold", torch.tensor(threshold, dtype=torch.float32))

    def forward(self, history, future):
        # The lagged increment always comes from an already observed cycle.
        length = future.shape[1]
        t = torch.arange(length, device=future.device)[None, :, None]
        delta = future.diff(dim=1, prepend=history[:, -1:])
        seasonal = history[:, -self.period - 1 :].diff(dim=1)[:, t.flatten() % self.period]
        innovation = delta - self.seasonal_coef * seasonal
        jump = delta.abs() > self.threshold
        last = torch.where(jump, t + 1, 0).cummax(1).values
        prev = torch.cat((torch.zeros_like(last[:, :1]), last[:, :-1]), dim=1)
        earlier = innovation.gather(1, (prev - 1).clamp_min(0))
        span = min(self.period, 12)
        # Avoid interpreting the return edge of a pulse as another onset.
        reverse = (earlier + innovation).abs() <= 0.5 * earlier.abs()
        returned = (prev > 0) & (t + 1 - prev <= span) & reverse
        offset = torch.where(jump & ~returned, innovation, 0.0)
        age = t + 1 - last
        survival = (1 - (age.float() / span).square()).clamp_min(0.0)
        correction = offset.gather(1, (last - 1).clamp_min(0)) * survival
        return future - torch.where(last > 0, correction, 0.0)


class Monitored(torch.nn.Module):
    def __init__(self, model, history, monitor):
        super().__init__()
        self.model = model
        self.history = history
        self.monitor = monitor

    def forward(self, x, z):
        x = x[:, -self.history :]
        if self.monitor is not None:
            z = self.monitor(x[:, :, 1:], z)
        return self.model(x, z)

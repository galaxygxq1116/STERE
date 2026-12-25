"""Causal level and within-cycle deviation in one position/velocity rollout."""
import torch
from torch import nn
from torch.nn import functional as F
from ts_benchmark.baselines.trajectory.continuous_memory import ContinuousMemory


def trailing(history, proposal, width):
    """A full causal window even at lead one, using the known history as padding."""
    values = torch.cat([history[:, 1 - width :], proposal], dim=1)
    return F.avg_pool1d(values.transpose(1, 2), width, 1).transpose(1, 2)


class LevelShape(ContinuousMemory):
    def __init__(self, **config):
        super().__init__(memory_mode="variable", **config)
        channels = config["series"] - 1
        self.level_state = nn.Sequential(
            nn.Linear(12 + 4 + channels * 3, 32), nn.SiLU(), nn.Linear(32, 2)
        )
        with torch.no_grad():
            self.level_state[-1].weight.mul_(0.1)
            self.level_state[-1].bias.copy_(torch.tensor([0.0, -1.75]))
        self.intervention = "normal"

    def initialize(self, history, *, horizon=None):
        init = super().initialize(history, horizon=horizon)
        return (*init, history[:, -3 * self.backbone.period :])

    def components(self, initialized, future, edit=None):
        base, history = initialized[:-1], initialized[-1]
        rel, initial, anchor, logits, obs, repaired = super().prepare(base, future, edit)
        mean, scale, *_, context, _, last = base
        p = self.backbone.period
        if edit is not None and edit.driver is not None:
            channel, delta = edit.driver
            future = future.clone()
            future[:, edit.lead, channel] += delta
        # A prefix-preserving decomposition before the trend transition.
        proposal = mean[:, :, 0] + scale[:, :, 0] * (anchor + rel)
        slow = trailing(history[:, :, :1], proposal[:, :, None], p)
        shape = proposal[:, :, None] - slow
        recent = history[:, -p:].mean(1, keepdim=True)
        # Route sustained evidence to the level. Bound individual standardized
        # displacements before integrating so a single outlier has bounded leverage.
        z = history[:, :, 1:]
        center = recent[:, :, 1:]
        width = z.std(1, keepdim=True, unbiased=False).clamp_min(0.15)

        def evidence(v):
            return ((v - center) / width).clamp(-3, 3)

        support = trailing(evidence(z), evidence(future), p)
        if self.intervention == "no_evidence":
            support = torch.zeros_like(support)
        target = recent[:, :, :1]
        if self.intervention == "global":
            target = mean[:, :, :1]
        features = torch.cat(
            [
                self.context_map(context)[:, None],
                target,
                last[:, :, None] - target,
                mean[:, :, :1] - target,
                scale[:, :, :1],
                center,
                width,
            ],
            -1,
        )
        features = features.expand(-1, future.shape[1], -1)
        delta, logit = self.level_state(torch.cat([features.clamp(-8, 8), support], -1)).chunk(
            2, -1
        )
        gain = logit.sigmoid()
        level = slow + gain * (target + delta - slow)
        if self.intervention == "off":
            level = slow
        return level, shape, slow, (rel, initial, anchor, logits, obs, repaired)

    def prepare(self, initialized, future, edit=None):
        level, shape, slow, base = self.components(initialized, future, edit)
        rel, initial, anchor, logits, obs, repaired = base
        if self.intervention != "off":
            rel = ((level + shape).squeeze(-1) - initialized[0][:, :, 0]) / initialized[1][
                :, :, 0
            ] - anchor
        return rel, initial, anchor, logits, obs, repaired

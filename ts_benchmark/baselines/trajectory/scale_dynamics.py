"""Separate the slow target level from fast changes before the trend recurrence."""
import math
import torch
from torch import nn
from ts_benchmark.baselines.trajectory.level_dynamics import LevelDynamics
from ts_benchmark.baselines.trajectory.world_model import latent_rollout


class ScaleDynamics(LevelDynamics):
    """Use globally standardized drivers to update the low-frequency component.

    For proposal q and equilibrium e, let B and L start at the historical mean.
        B_t = rho B_{t-1} + (1-rho) q_t
        L_t = rho L_{t-1} + (1-rho) (q_t + gain (e_t-q_t))
    Use L_t + (q_t-B_t) as the input of the existing position/velocity system.
    Only L-B needs to be propagated, initialized at zero. The instant control
    uses the same parameters, but rho=0 so there is no slow state.
    """

    def __init__(self, *, instant, **config):
        super().__init__(transition="relax", **config)
        self.instant = instant
        self.rho = 0.0 if instant else math.exp(-2.0 / config["period"])
        self.update_strength = nn.Linear(64, 1)
        self.context_map = nn.Linear(64, 12)
        self.equilibrium = nn.Sequential(
            nn.Linear(12 + 2 * (config["series"] - 1) + 2, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.update_strength.weight)
        nn.init.constant_(self.update_strength.bias, -1.5)
        nn.init.zeros_(self.equilibrium[-1].bias)
        with torch.no_grad():
            self.equilibrium[-1].weight.mul_(0.1)

    def level_change(self, init, relative, anchor, future):
        mean, scale, _, _, ref, _, context, _, _ = init
        proposal = mean[:, :, 0] + scale[:, :, 0] * (anchor + relative)
        # Mix global values with innovations measured in the historical frame.
        innovation = ((future - mean[:, :, 1:]) / scale[:, :, 1:] - ref).clamp(-8, 8)
        summary = torch.cat((self.context_map(context), mean[:, 0, :1], scale[:, 0, :1]), dim=-1)
        inputs = torch.cat(
            (summary[:, None].expand(-1, future.shape[1], -1), future.clamp(-8, 8), innovation),
            dim=-1,
        )
        equilibrium = self.equilibrium(inputs).squeeze(-1)
        gain = self.update_strength(context).sigmoid()
        drive = gain * (equilibrium - proposal)
        if self.instant:
            return drive
        return latent_rollout(
            (1 - self.rho) * drive[..., None], gain.new_full(gain.shape, self.rho)
        ).squeeze(-1)

    def prepare(self, initialized, future, edit=None):
        relative, initial, anchor, logits, obs, repaired = super().prepare(
            initialized, future, edit
        )
        if edit is not None and edit.driver is not None:
            channel, delta = edit.driver
            future = future.clone()
            future[:, edit.lead, channel] += delta
        delta = self.level_change(initialized, relative, anchor, future)
        return relative + delta / initialized[1][:, :, 0], initial, anchor, logits, obs, repaired


class SplitHistoryDynamics(ScaleDynamics):
    """Condition only the slow level on history beyond the short context.

    Short inputs reproduce ScaleDynamics exactly. With extra history the
    equilibrium is shifted by the difference of global and recent levels.
    Its effect grows as gain*(1-rho**t) through the same slow transition.
    """

    def __init__(self, *, recent, **config):
        super().__init__(instant=False, **config)
        self.recent = recent

    def initialize(self, history, *, horizon=None):
        state = super().initialize(history[:, -self.recent :], horizon=horizon)
        extra = history[:, :, 0].mean(dim=1, keepdim=True) - state[0][:, :, 0]
        if history.shape[1] <= self.recent:
            extra = torch.zeros_like(extra)
        return (*state, extra)

    def prepare(self, initialized, future, edit=None):
        state, difference = initialized[:-1], initialized[-1]
        relative, initial, anchor, logits, obs, repaired = super().prepare(state, future, edit)
        gain = self.update_strength(state[6]).sigmoid()
        t = torch.arange(1, future.shape[1] + 1, device=future.device, dtype=future.dtype)
        shift = gain * difference * (1 - self.rho ** t[None])
        return relative + shift / state[1][:, :, 0], initial, anchor, logits, obs, repaired

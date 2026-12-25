"""An editable target level, slope state, and exogenous drive for DAG forecasts."""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn

from ts_benchmark.baselines.trajectory.world_model import LatentWorldModel, latent_rollout


MODES = ("state_direct", "state_trend")


@dataclass(frozen=True)
class StateEdit:
    lead: int
    level: Optional[torch.Tensor] = None
    trend: Optional[torch.Tensor] = None
    driver: Optional[Tuple[int, torch.Tensor]] = None


def stable_trend(forcing, fast, slow, initial):
    """Advance position with its actual increment as the velocity state."""
    shifted = forcing - initial
    # Equivalent to v[t]=a*b*v[t-1]-(1-a)*(1-b)*p[t-1]+forcing[t], p[t]=p[t-1]+v[t].
    first = latent_rollout(shifted[..., None], fast)
    position = initial + latent_rollout(first, slow).squeeze(-1)
    return position, position.diff(dim=1, prepend=initial)


def trend_forcing(relative, decay, initial):
    fast = 0.12 + 0.60 * decay[:, 20:21]
    slow = 0.07 + 0.38 * decay[:, -5:-4]
    gain = (1 - fast) * (1 - slow)
    # Lead compensation preserves immediate changes while the recurrence carries disturbances.
    lead = fast / (1 - fast) + slow / (1 - slow)
    previous = torch.cat((relative[:, :1], relative[:, :-1]), dim=1)
    forcing = initial + gain * (relative - initial + lead * (relative - previous))
    return forcing, fast, slow


class EditableStateModel(nn.Module):
    def __init__(self, history, horizon, series, period, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown editable state model: {mode}")
        self.mode = mode
        self.horizon = horizon
        self.backbone = LatentWorldModel(history, horizon, series, period, "latent_raw")
        self.anchor = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.anchor[-1].weight)
        nn.init.zeros_(self.anchor[-1].bias)

    def initialize(self, history, *, horizon=None):
        base, context, season = self.backbone.initialize_components(history, horizon=horizon)
        # Use one flat tensor tuple so training can slice a paired corrupted minibatch.
        return (*base, context, season, history[:, -1:, 0])

    def prepare(self, initialized, future, edit=None):
        if edit is not None and not 0 <= edit.lead < future.shape[1]:
            raise ValueError("The edit must target a prediction lead")
        mean, scale, _, level, reference, decay, context, season, last = initialized
        target_scale, target_mean = scale[:, :, 0], mean[:, :, 0]
        observation, repaired, logits = self.backbone.observe(initialized[:6], future)
        effective = 0.5 * (observation + repaired)
        if edit is not None and edit.driver is not None:
            channel, delta = edit.driver
            if not 0 <= channel < future.shape[-1]:
                raise ValueError("Unknown exogenous channel")
            effective = effective.clone()
            effective[:, edit.lead, channel] += delta / scale[:, 0, channel + 1]
        state = self.backbone.forced_state(initialized[:6], effective, logits)
        anchor = (level - season)[:, :1] + self.anchor(context)
        relative = season + self.backbone.decoder(state).squeeze(-1)
        initial = (last - target_mean) / target_scale - anchor
        return relative, initial, anchor, logits, observation, repaired

    def forecast(self, initialized, future, edit=None):
        relative, initial, anchor, logits, _, repaired = self.prepare(initialized, future, edit)
        mean, scale, _, _, reference, decay, *_ = initialized
        target_scale, target_mean = scale[:, :, 0], mean[:, :, 0]
        if self.mode == "state_trend":
            forcing, fast, slow = trend_forcing(relative, decay, initial)
            if edit is not None and edit.trend is not None:
                forcing = forcing.clone()
                forcing[:, edit.lead] += edit.trend / target_scale[:, 0]
            relative, velocity = stable_trend(forcing, fast, slow, initial)
        else:
            if edit is not None and edit.trend is not None:
                raise ValueError("The directly decoded model has no editable trend state")
            velocity = relative.diff(dim=1, prepend=initial)

        anchor = (anchor * target_scale + target_mean).expand_as(relative)
        if edit is not None and edit.level is not None:
            # The intervened level persists with the same unit transition as the initial level.
            anchor = anchor.clone()
            anchor[:, edit.lead :] += edit.level.reshape(-1, 1)
        forecast = anchor + relative * target_scale
        repaired = repaired * scale[:, :, 1:] + mean[:, :, 1:]
        reference = reference * scale[:, :, 1:] + mean[:, :, 1:]
        return forecast[:, :, None], logits, repaired, reference, (anchor, velocity * target_scale)

    def forward(self, history, future, edit=None):
        return self.forecast(self.initialize(history), future, edit)

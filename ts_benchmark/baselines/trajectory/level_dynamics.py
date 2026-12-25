"""Propagate a transient level discrepancy inside the target trend dynamics."""
import torch
from torch import nn
from ts_benchmark.baselines.trajectory.editable_state import EditableStateModel


class LevelDynamics(EditableStateModel):
    """Initialize a decaying displacement relative to the latent trajectory.

    In offset mode a decaying discrepancy from the first proposal shifts
    the proposed trajectory. In relax mode the last observation attracts
    each new proposal with decreasing strength. Both act before the trend
    recurrence. Shared variants learn two constants per dataset.
    """

    def __init__(self, *, transition, **config):
        super().__init__(**config, mode="state_trend")
        if transition not in ("offset", "relax", "shared", "relax_shared"):
            raise ValueError(transition)
        self.transition = transition
        self.memory = nn.Linear(64, 2)
        nn.init.zeros_(self.memory.weight)
        with torch.no_grad():
            self.memory.bias.copy_(torch.tensor([1.1, 1.7]))

    def coefficients(self, context):
        features = torch.zeros_like(context) if self.transition.endswith("shared") else context
        admission, retention = self.memory(features).sigmoid().chunk(2, dim=-1)
        return admission, 0.995 * retention

    def prepare(self, initialized, future, edit=None):
        relative, initial, anchor, logits, observation, repaired = super().prepare(
            initialized, future, edit
        )
        admission, retention = self.coefficients(initialized[6])
        steps = torch.arange(1, relative.shape[1] + 1, device=relative.device, dtype=relative.dtype)
        carry = admission * retention.pow(steps[None])
        reference = relative if self.transition.startswith("relax") else relative[:, :1]
        position = relative + carry * (initial - reference)
        return position, initial, anchor, logits, observation, repaired

    def forward(self, history, future, edit=None):
        return self.forecast(self.initialize(history, horizon=future.shape[1]), future, edit)

"""Estimate the costs of declining and accepting a turn revision."""
from torch import nn
from .turn_revision import RevisionDecoder

# component order: trajectory, false alarm, missed turn
TERMS = {
    "path_cost": (0,),
    "false_cost": (0, 1),
    "miss_cost": (0, 2),
    "dual": (0, 1, 2),
    "exo_dual": (0, 1, 2),
    "net_cost": (0, 1, 2),
}


class Decision(nn.Module):
    def __init__(self, mode="dual"):
        super().__init__()
        assert mode in TERMS
        self.mode = mode
        self.net = nn.Sequential(nn.Linear(14, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def log_cost(self, exo, state):
        return self.net(exo if self.mode == "exo_dual" else state).clamp(-8.0, 8.0)

    def forward(self, exo, state):
        # Squared interpolation risk C_reject*(1-a)^2 + C_accept*a^2
        # has minimizer sigmoid(log C_reject - log C_accept).
        reject, accept = self.log_cost(exo, state).unbind(-1)
        return reject - accept


class ValueDecoder(RevisionDecoder):
    """The existing propagation kernel consumes the risk-minimizing fraction."""

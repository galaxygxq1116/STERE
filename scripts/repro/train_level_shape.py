from pathlib import Path
from train_horizon_alignment import experiment, official_pairs
from train_horizon_alignment import score_leads
from ts_benchmark.baselines.trajectory.continuous_memory import ContinuousMemory

OUT = Path("artifacts/dag_level_shape/official_w_future_v1")


def split_loss(err):
    # Independent terms for the segment's average displacement and centered path.
    bias = err.mean(1, keepdim=True)
    return score_leads(err) + 0.35 * bias.abs().mean() + 0.15 * (err - bias).abs().mean()


def build(arm, config):
    if arm == "loss":
        return ContinuousMemory(memory_mode="variable", **config)
    from ts_benchmark.baselines.trajectory.causal_level_shape import LevelShape

    if arm not in ("split", "joint"):
        raise ValueError(arm)
    return LevelShape(**config)

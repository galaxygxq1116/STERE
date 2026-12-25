"""Train a separate STERE model per factorial cell. No warm start across jobs."""
from pathlib import Path
import run_v3_seeds as r

ROOT = Path("artifacts/stere_retrain")
ARMS = ("ABC", "base", "A", "AB", "B", "C", "AC", "BC")


def setup(root):
    r.sel.BASE = root / "base"
    r.sel.OUT = root / "selective"
    r.teacher.OUT = r.utility.OUT = r.release.PRIOR = root / "conditional"
    r.release.OUT = root / "timed"


def fit_base(pair, seed, device, root):
    """Never reuse another ablation cell's fitted model."""
    setup(root)
    folder = root / "selective" / f"seed_{seed}" / pair[0][0]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").is_file():
        return
    r.base.experiment(
        pair,
        r.sel.BASE / "loss",
        device,
        seed,
        {"loss": ("paired", "segments")},
        model_factory=r.base.build,
        segment_score=r.base.split_loss,
    )
    r.sel.fit(pair, seed, device, folder)

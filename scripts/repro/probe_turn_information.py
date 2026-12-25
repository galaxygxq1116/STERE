from pathlib import Path
import numpy as np

OUT = Path("artifacts/dag_turn_information/official_w_future_v1")


def read(folder, name, seed, scope):
    with np.load(OUT / folder / f"seed_{seed}" / name / (scope + ".npz")) as f:
        return dict(f)

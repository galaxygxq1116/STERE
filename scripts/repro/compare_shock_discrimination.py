import csv
import numpy as np
from compare_trajectory_forecast import strong_turns, turn_metrics


def target_turns(values, train_end):
    y = values[:, 0]
    train_abs = np.abs(np.diff(y[:train_end]))
    cutoff = np.quantile(train_abs[train_abs > 1e-8], 0.75)
    observed = np.zeros(len(y), dtype=np.int8)
    observed[1:-1] = strong_turns(np.diff(y[None, :], axis=1), cutoff)[0]
    return float(cutoff), observed


def write_csv(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)

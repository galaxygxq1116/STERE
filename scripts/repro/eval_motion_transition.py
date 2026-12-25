import numpy as np
from eval_turn_motion import score, target_turns


def metrics(p, data, cutoff, key):
    y, turn, tail = data["y"], data["turn"], data["tail"]
    valid = (turn[:, :-5] != 0) | (turn[:, 1:-4] != 0) | (turn[:, 2:-3] != 0)
    row = score(p, y, cutoff, valid, turn, tail, key)
    err = (p - y).astype(np.float64)
    mean = err.mean(1, keepdims=True)
    dy = np.diff(y, axis=1, prepend=tail[:, -1:])
    dp = np.diff(p, axis=1, prepend=tail[:, -1:])
    changed = abs(dy) > 1e-6
    row.update(
        shape_mse=float(np.square(err - mean).mean()),
        level_mse=float(np.square(mean).mean()),
        increment_mae=float(np.abs(dp - dy).mean()),
        trend=float((dy[changed] * dp[changed] > 0).mean()),
        first6_mae=float(abs(err[:, :6]).mean()),
        last6_mae=float(abs(err[:, -6:]).mean()),
    )
    return row

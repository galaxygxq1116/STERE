import numpy as np
from cache_turn_information import target_turns
from eval_timed_release import turn_metrics


def score(pred, target, cutoff, event, turn, tail, key):
    error = (pred - target).astype(np.float64)
    metrics = turn_metrics(target, pred, cutoff)
    e = abs(error[:, :-5])
    region = e[event]

    # Signed minimum of the incoming and outgoing step. Zero for monotone motion.
    def bend(y):
        delta = np.diff(y, axis=1, prepend=tail[:, -1:])
        a, b = delta[:, :-1], delta[:, 1:]
        return np.where(a * b < 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)

    known = turn[:, :-1] != 0
    actual = bend(target)[known]
    estimate = bend(pred)[known]
    return dict(
        **key,
        windows=len(pred),
        mae_norm=np.abs(error).mean(),
        mse_norm=np.square(error).mean(),
        turn_mae=region.mean() if region.size else None,
        other_mae=e[~event].mean(),
        bend_mae=float(abs(estimate - actual).mean()) if known.any() else None,
        reversed=float((estimate * actual < 0).mean()) if known.any() else None,
        **metrics,
    )

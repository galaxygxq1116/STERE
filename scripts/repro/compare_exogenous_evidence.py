import numpy as np


def bootstrap(frame, task, columns, comparisons):
    rng = np.random.default_rng(4219)
    for metric in columns:
        table = frame.pivot(index="dataset", columns="model", values=metric)
        for left, right in comparisons:
            delta = (table[left] - table[right]).dropna().to_numpy()
            low, high = np.quantile(
                rng.choice(delta, size=(10000, len(delta))).mean(1), [0.025, 0.975]
            )
            yield {
                "task": task,
                "metric": metric,
                "left": left,
                "right": right,
                "datasets": len(delta),
                "difference": float(delta.mean()),
                "low": float(low),
                "high": float(high),
            }

"""Perturb one observed future covariate value in original DAG. No retraining."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from evaluate_channel_constraint import load_reproduction
from run_official_suite import official_jobs, ROOT
from scipy.stats import rankdata

out = ROOT / "artifacts/motivation"
meta = pd.read_csv(out / "metadata.csv")
rows = []


@torch.inference_mode()
def run(job, collect=None):
    name, L, H = job[:3]
    s = load_reproduction(job)
    a = s.values.astype("float64")
    md = meta[(meta.dataset == name) & (meta.horizon == H)].iloc[0]
    assert s.train_end == md.train and s.test_start == md.train + md.val
    raw = (
        pd.read_csv(ROOT / "dataset/forecasting" / job[3]["--data-name-list"])
        .data.to_numpy(dtype=float)
        .reshape(-1, len(a))
        .T
    )
    x = ((raw - raw[: s.train_end].mean(0)) / np.maximum(raw[: s.train_end].std(0), 1e-8))[:, :-1]
    assert np.allclose(x, a[:, 1:], atol=1e-5)
    dx = np.diff(x, axis=0, prepend=x[:1])
    t0 = np.arange(L, len(a) - H + 1)
    z = dx / np.maximum((x[t0] - x[t0 - 1])[: s.train_end - H + 1 - L].std(0), 1e-8)
    amp = abs(z).max(1)
    assert abs(np.quantile(amp[L : s.train_end - H + 1], 0.9) - md.p90) < 0.001
    for split, start, end in [("test", s.test_start, len(a)), ("val", s.train_end, s.test_start)]:
        if collect is not None and split != "test":
            continue
        ix = s.origins(start, end)
        ix = ix[amp[ix] > np.quantile(amp[L : s.train_end - H + 1], 0.9)]
        preds = []
        for pos in range(0, len(ix), 64):
            t = ix[pos : pos + 64]
            hist = torch.FloatTensor(a[t[:, None] + np.arange(-L, 0)])
            future = torch.FloatTensor(a[t[:, None] + np.arange(H), 1:])
            half = future.clone()
            c = abs(z[t]).argmax(1)
            r = np.arange(len(t))
            half[r, 0, c] = (future[r, 0, c] + hist[r, -1, c + 1]) * 0.5
            orig = s.dag(hist, future)[0][:, :, 0].numpy()
            alt = s.dag(hist, half)[0][:, :, 0].numpy()
            preds.append(np.stack([orig, alt], 1))
        pred = np.concatenate(preds)
        actual = a[ix[:, None] + np.arange(H), 0]
        err = abs(pred - actual[:, None, :])
        for scope, w in [("first", 1), ("whole", H)]:
            v = err[:, :, :w].mean(2)
            d = v[:, 1] - v[:, 0]
            if collect is not None and scope == "whole":
                collect(name, ix, amp[ix], d, raw[:, -1], s.train_end, L, H)
            for tol in [1e-6, 0.001]:
                keep = d > tol
                weak = d < -tol
                mask = keep | weak
                auc = (
                    (rankdata(amp[ix][mask])[keep[mask]].sum() - keep.sum() * (keep.sum() + 1) / 2)
                    / (keep.sum() * weak.sum())
                    if keep.any() and weak.any()
                    else np.nan
                )
                rows.append(
                    dict(
                        dataset=name,
                        span=md.span,
                        split=split,
                        scope=scope,
                        tol=tol,
                        events=len(d),
                        keep=keep.sum(),
                        weaken=weak.sum(),
                        ties=(~mask).sum(),
                        keep_pct=100 * keep.mean(),
                        weaken_pct=100 * weak.mean(),
                        auc=auc,
                        mae_keep=v[:, 0].mean(),
                        mae_half=v[:, 1].mean(),
                        gain=d.mean(),
                        mean_abs_gain=abs(d).mean(),
                    )
                )
    print(name, H, flush=True)


if __name__ == "__main__":
    for j in official_jobs():
        run(j)
        pd.DataFrame(rows).to_csv(out / "dag_jump.csv", index=False)

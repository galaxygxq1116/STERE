"""Descriptive statistics and ridge controls for the report. See python run.py diagnostics."""
import os

for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from run_official_suite import official_jobs, ROOT

OUT = ROOT / "artifacts/motivation"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1301)
matched = []
patterns = []
rows = []
utility = []
meta = []
profiles = []


def scale(x, n):
    return (x - x[:n].mean(0)) / np.maximum(x[:n].std(0), 1e-8)


def ci(v, block):
    # paired circular moving-block bootstrap of the mean difference
    size = len(v)
    c = np.r_[0, np.cumsum(np.tile(v, 2))]
    starts = rng.integers(size, size=(2000, int(np.ceil(size / block))))
    ends = starts + block
    ends[:, -1] -= starts.shape[1] * block - size
    return np.quantile((c[ends] - c[starts]).sum(1) / size, [0.025, 0.975])


def fit(x, y, n):
    # ridge with train-standardized columns and unpenalized intercept
    a = x[:n]
    return np.linalg.solve(a.T @ a + 0.001 * n * np.eye(x.shape[1]), a.T @ (y[:n] - y[:n].mean(0)))


for name, L, H, opt in official_jobs():
    cfg = json.loads((ROOT / "config" / opt["--config-path"]).read_text())["evaluation_config"][
        "strategy_args"
    ]
    assert json.loads(opt["--strategy-args"])["target_channel"] == [-1]
    frame = pd.read_csv(ROOT / "dataset/forecasting" / opt["--data-name-list"])
    names = list(frame.cols.unique())
    N = len(frame) // len(names)
    assert (frame.cols.to_numpy().reshape(-1, N) == np.array(names)[:, None]).all()
    same_dates = (frame.date.to_numpy().reshape(-1, N) == frame.date.to_numpy()[:N]).all()
    a = frame.data.to_numpy(dtype=float).reshape(-1, N).T
    assert np.isfinite(a).all()
    te = int(N * cfg["tv_ratio"])
    tr = int(
        te * cfg["train_ratio_in_tv"].get(name + ".csv", cfg["train_ratio_in_tv"]["__default__"])
    )
    a = scale(a, tr)
    x = a[:, :-1]
    y = a[:, -1]
    period = 7 if H in (10, 30) else 48 if name.startswith("Sdwpfm") else 24
    t = np.arange(L, N - H + 1)
    n = tr - H + 1 - L
    assert t[n - 1] + H == tr
    target = np.lib.stride_tricks.sliding_window_view(y, H)[L:]
    # State and nonlinear main effects are present even without interactions.
    state = scale(np.c_[y[t - 1], y[t - 1] - y[t - 5], y[t - 1] - 2 * y[t - 2] + y[t - 3]], n).clip(
        -4, 4
    )
    hist = np.c_[
        y[t[:, None] - [1, 2, 3, 4, 5, 6, period, period + 1]],
        x[t - 1],
        x[t - 2],
        x[t - period],
        state,
        abs(state),
        state**2,
        np.sin(2 * np.pi * t / period),
        np.cos(2 * np.pi * t / period),
    ]
    hist = scale(hist, n)
    dx = x[t] - x[t - 1]
    z = dx / np.maximum(dx[:n].std(0), 1e-8)
    strength = abs(z).max(1)
    # Isolate largest per-channel standardized jump (single channel attenuation).
    k = abs(z).argmax(1)
    half = z.copy()
    half[np.arange(len(t)), k] *= 0.5

    def design(u):
        u = u.clip(-8, 8)
        return np.c_[u, abs(u), u**2], (state[:, :, None] * u[:, None, :]).reshape(len(u), -1)

    main, inter = design(z)
    altered, _ = design(half)
    # Remove history-predictable component. All comparisons use same history forecast.
    basecoef = fit(hist, target, n)
    M = scale(main, n)
    Malt = M + (altered - main) / np.maximum(main[:n].std(0), 1e-8)
    J = scale(inter, n)
    Mres = M - hist @ fit(hist, M, n)
    Jres = J - hist @ fit(hist, J, n)
    train_res = target[:n] - target[:n].mean(0) - hist[:n] @ basecoef
    b = fit(Mres, train_res, n)
    joint = np.c_[Mres, Jres]
    bj = fit(joint, train_res, n)
    # Same response at every lead is the projection of the flexible update on constants.
    span = "short" if H in (10, 24) else "long"
    meta.append(
        dict(
            dataset=name,
            span=span,
            N=N,
            train=tr,
            val=te - tr,
            test=N - te,
            history=L,
            horizon=H,
            train_windows=n,
            dates_aligned=same_dates,
            target=names[-1],
            covariates=" | ".join(names[:-1]),
            p90=np.quantile(strength[:n], 0.9),
        )
    )
    for part, start, end in [("val", tr, te), ("test", te, N)]:
        ix = np.flatnonzero((t >= start) & (t + H <= end))
        assert len(ix) == end - start - H + 1
        r = target[ix] - target[:n].mean(0) - hist[ix] @ basecoef
        add = Mres[ix] @ b
        interact = joint[ix] @ bj
        reduced = add + (Malt[ix] - M[ix]) @ b
        fixed = add.mean(1, keepdims=True)
        info = dict(dataset=name, span=span, split=part, H=H, windows=len(ix))
        # Descriptive trajectory patterns relative to the last observed target.
        # No future target enters event selection or predictor fitting.
        width = max(1, H // 4)
        delta = y[t] - y[t - 1]
        cut = np.quantile(abs(delta[:n]), 0.75)
        early = delta[ix]
        late = target[ix, -width:] - y[t[ix] - 1, None]
        big = strength[ix] > np.quantile(strength[:n], 0.9)
        if span == "short":
            # Compare matched large jumps across opposite historical directions.
            # Match without replacement within channel, sign, and 10% amplitude bins.
            slope = y[t[ix] - 1] - y[t[ix] - 5]
            cells = {}
            for i in np.flatnonzero(big & (abs(slope) > 1e-7)):
                channel = k[ix[i]]
                key = (
                    channel,
                    np.sign(z[ix[i], channel]),
                    int(np.floor(np.log(strength[ix[i]]) / np.log(1.1))),
                )
                cells.setdefault(key, ([], []))[int(slope[i] > 0)].append(i)
            pairs = []
            for left, right in cells.values():
                pairs.extend(zip(left, right))
            if pairs:
                down, up = np.array(pairs).T
                # directional contrasts; remove additive history and exogenous forecast
                # as a check against the inertia of the target.
                residual = r[:, 0] - add[:, 0]
                matched.append(
                    dict(
                        dataset=name,
                        split=part,
                        events=big.sum(),
                        pairs=len(pairs),
                        up_delta=early[up].mean(),
                        down_delta=early[down].mean(),
                        raw_gap=(early[up] - early[down]).mean(),
                        residual_gap=(residual[up] - residual[down]).mean(),
                        max_amp_ratio=np.exp(
                            abs(np.log(strength[ix[up]] / strength[ix[down]])).max()
                        ),
                    )
                )
            else:
                matched.append(dict(dataset=name, split=part, events=big.sum(), pairs=0))
        for tag, grp in [("large", big), ("other", ~big)]:
            valid = grp & (abs(early) > cut)
            ratio = late[valid] / early[valid, None]
            for threshold in [0.25, 0.5, 0.75]:
                back = (abs(ratio) <= threshold).mean(1) > 0.5
                stay = (ratio > threshold).mean(1) > 0.5
                patterns.append(
                    dict(
                        **info,
                        group=tag,
                        threshold=threshold,
                        total=grp.sum(),
                        selected=valid.sum(),
                        returned=back.sum(),
                        persistent=stay.sum(),
                        other=(~(back | stay)).sum(),
                    )
                )
        for label, ref, pred in [
            ("state", r - add, r - interact),
            ("duration", r - fixed, r - add),
            ("level", r.mean(1, keepdims=True), (r - add).mean(1, keepdims=True)),
            ("shape", r - r.mean(1, keepdims=True), r - add - (r - add).mean(1, keepdims=True)),
            ("first", r[:, :1] - add[:, :1], r[:, :1] - interact[:, :1]),
        ]:
            loss = (ref**2).mean(1)
            diff = loss - (pred**2).mean(1)
            block = max(period, H)
            lo, hi = ci(diff, block) / loss.mean() * 100
            rows.append(
                dict(
                    **info,
                    metric=label,
                    ref_mse=loss.mean(),
                    mse=loss.mean() - diff.mean(),
                    gain_pct=100 * diff.mean() / loss.mean(),
                    lo=lo,
                    hi=hi,
                    blocks=len(ix) / block,
                    mae_gain_pct=100 * (1 - abs(pred).mean() / abs(ref).mean()),
                )
            )
        for q in [0.9, 0.95]:
            mask = strength[ix] > np.quantile(strength[:n], q)
            for scope, w in [("first", 1), ("whole", H)]:
                d = (abs(r[:, :w] - reduced[:, :w]) - abs(r[:, :w] - add[:, :w])).mean(1)[mask]
                amp = strength[ix][mask]
                keep = d > 1e-8
                weaken = d < -1e-8
                active = keep | weaken
                auc = (
                    (rankdata(amp[active])[keep[active]].sum() - keep.sum() * (keep.sum() + 1) / 2)
                    / (keep.sum() * weaken.sum())
                    if keep.any() and weaken.any()
                    else np.nan
                )
                utility.append(
                    dict(
                        **info,
                        scope=scope,
                        q=q,
                        events=len(d),
                        keep=keep.sum(),
                        weaken=weaken.sum(),
                        ties=(~active).sum(),
                        keep_pct=100 * keep.mean(),
                        weaken_pct=100 * weaken.mean(),
                        auc=auc,
                        mean_gain=d.mean(),
                        mean_abs_gain=abs(d).mean(),
                        keep_material=(d > 0.001).sum(),
                        weaken_material=(d < -0.001).sum(),
                    )
                )
        for j in range(H):
            profiles.append(
                dict(
                    **info,
                    lead=j + 1,
                    add_rms=np.sqrt(np.mean(add[:, j] ** 2)),
                    state_gain=np.mean(
                        (r[:, j] - add[:, j]) ** 2 - (r[:, j] - interact[:, j]) ** 2
                    ),
                    duration_gain=np.mean(
                        (r[:, j] - fixed[:, 0]) ** 2 - (r[:, j] - add[:, j]) ** 2
                    ),
                )
            )
    print(name, H, flush=True)
for file, data in [
    ("matched", matched),
    ("patterns", patterns),
    ("metadata", meta),
    ("paired", rows),
    ("utility", utility),
    ("leads", profiles),
]:
    pd.DataFrame(data).to_csv(OUT / (file + ".csv"), index=False)

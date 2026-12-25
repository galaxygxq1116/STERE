from pathlib import Path
import numpy as np
import torch
from train_selective_level import (
    build,
    SelectiveLevel,
    emit,
    save_report,
    step_period,
    sample_origins,
    data_batches,
    load_reproduction,
    cache,
    loss_fn,
    LEVELS,
)
from train_level_shape import split_loss
from train_horizon_alignment import fit

OUT = Path("artifacts/dag_conditional_utility/official_w_future_v1")


def fold(pair, seed, device):
    name, horizon_input, horizon = pair[1][:3]
    recent, prefix = pair[0][1:3]
    d = load_reproduction(pair[1])
    fit_end = int(d.train_end * 0.65)
    lab_start = int(d.train_end * 0.75)
    # Re-standardize within the historical fold, before using its later quarter.
    v = d.values[: d.train_end].astype(np.float64)
    raw = v[:fit_end]
    v = ((v - raw.mean(0)) / np.maximum(raw.std(0), 1e-6)).astype(np.float32)
    cfg = dict(history=horizon_input, horizon=horizon, series=v.shape[1], period=step_period(name))
    torch.manual_seed(seed)
    m = SelectiveLevel(build("loss", cfg), v[:fit_end, 1:], cfg["period"]).to(device)
    return m, v, fit_end, lab_start


def train(pair, seed, device, folder):
    _, h, n = pair[1][:3]
    _, near, prefix = pair[0][:3]
    model, v, end, start = fold(pair, seed, device)
    b = data_batches(v, h, n, device)
    tr = sample_origins(np.arange(h, end - n + 1), 1536)
    va = sample_origins(np.arange(end, start - n + 1), 384)
    assert tr[-1] + n <= end <= va[0] and va[-1] + n <= start < len(v) - n
    model.core.requires_grad_(True)
    info = fit(
        model.core,
        b,
        tr,
        va,
        h,
        prefix,
        "segments",
        seed,
        near_history=near,
        segment_score=split_loss,
    )
    model.core.eval().requires_grad_(False)

    def cached(ids):
        return [cache(model, b, ids, j[2], j[1]) for j in pair]

    tset, vset = cached(tr), cached(va)
    lev = b.values.new_tensor(LEVELS)
    opt = torch.optim.AdamW(model.displacement.parameters(), lr=0.002, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    best = np.inf
    for epoch in range(1, 13):
        order = rng.permutation(len(tr))
        for i in range(0, len(order), 128):
            ix = torch.as_tensor(order[i : i + 128], device=device)
            loss = sum(loss_fn(model, t, lev, ix) for t in tset) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.displacement.parameters(), 2.0)
            opt.step()
        with torch.no_grad():
            risk = float(sum(loss_fn(model, t, lev, None) for t in vset) / 2)
        if risk < best:
            best = risk
            chosen = epoch
            weights = {k: v.detach().clone() for k, v in model.displacement.state_dict().items()}
    model.displacement.load_state_dict(weights)
    emit(folder / "teacher.pt", dict(weights={k: v.cpu() for k, v in model.state_dict().items()}))
    save_report(
        folder,
        dict(
            dataset=pair[0][0],
            seed=seed,
            device=str(device),
            train_end=end,
            label_start=start,
            label_end=len(v),
            train=len(tr),
            val=len(va),
            epoch=info["epoch"],
            q_epoch=chosen,
        ),
    )

import argparse
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from compare_exogenous_evidence import bootstrap
from compare_shock_discrimination import target_turns, turn_metrics, write_csv
from evaluate_channel_constraint import load_reproduction
from evaluate_contextual_fusion import metrics
from run_official_suite import official_jobs
from train_anchored_response import emit
from train_event_response import SEEDS
from train_exogenous_evidence import save_report
from train_joint_dag import Batches
from train_lagged_channel import sample_origins
from train_world_model import step_period
from ts_benchmark.baselines.trajectory.editable_state import EditableStateModel

PILOT = {"NP", "Energy", "Sdwpfm2", "Rapel"}
ARMS = {
    "short_history_prefix": ("short", "prefix"),
    "long_history_prefix": ("long", "prefix"),
    "short_history_segments": ("short", "segments"),
    "long_history_segments": ("long", "segments"),
    "long_history_uniform": ("long", "uniform"),
}
MATCHED = {"long_history_uniform_matched": ("long", "uniform_matched")}
SETTINGS = {
    "fit_windows": 3072,
    "validation_windows": 768,
    "batch": 128,
    "epochs": 14,
    "lr": 0.002,
    "slope_weight": 0.12,
    "reference_weight": 0.08,
}


def official_pairs(datasets, pilot):
    grouped = defaultdict(dict)
    for job in official_jobs():
        dataset, _, horizon = job[:3]
        if (not datasets or dataset in datasets) and (not pilot or dataset in PILOT):
            grouped[dataset]["short" if horizon <= 24 else "long"] = job
    return [(pair["short"], pair["long"]) for pair in grouped.values()]


def data_batches(values, history, horizon, device):
    return Batches(values, SimpleNamespace(seq_len=history, pred_len=horizon), device)


def forecast(model, history, future):
    initial = model.initialize(history, horizon=future.shape[1])
    point, _, _, reference, _ = model.forecast(initial, future)
    return point[..., 0], reference


def score_leads(error):
    return error.abs().mean() + SETTINGS["slope_weight"] * error.diff(dim=1).abs().mean()


@torch.inference_mode()
def validation(model, data, origins, history, prefix, fit_tail):
    near, tail = [], []
    for start in range(0, len(origins), SETTINGS["batch"]):
        x, z, y = data.tensors(origins[start : start + SETTINGS["batch"]])
        length = z.shape[1] if fit_tail else prefix
        point, _ = forecast(model, x[:, -history:], z[:, :length])
        error = (point - y[:, :length]).abs()
        near.append(error[:, :prefix].mean(dim=1))
        if fit_tail:
            tail.append(error[:, prefix:].mean(dim=1))
    return {
        "prefix_mae": float(torch.cat(near).mean()),
        "tail_mae": float(torch.cat(tail).mean()) if tail else None,
    }


def fit(
    model,
    data,
    train,
    val,
    history,
    prefix,
    objective,
    seed,
    *,
    near_history=None,
    segment_score=score_leads,
):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, SETTINGS["epochs"], eta_min=0.0002
    )
    fit_tail = objective != "prefix"
    records, best_epoch, best_score, chosen = [], 0, float("inf"), None
    for epoch in range(1, SETTINGS["epochs"] + 1):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order), SETTINGS["batch"]):
            x, z, y = data.tensors(order[start : start + SETTINGS["batch"]])
            length = z.shape[1] if fit_tail else prefix
            point, reference = forecast(model, x[:, -history:], z[:, :length])
            error = point - y[:, :length]
            if near_history is not None:
                # The two tasks have distinct observation budgets. Share all
                # parameters but supervise each task using its own inputs.
                assert objective == "segments"
                near, reference = forecast(model, x[:, -near_history:], z[:, :prefix])
                main = segment_score(near - y[:, :prefix]) + segment_score(error[:, prefix:])
            elif objective == "uniform":
                main = score_leads(error)
            elif objective == "uniform_matched":
                near_weight = prefix / length
                main = 2 * (
                    near_weight * score_leads(error[:, :prefix])
                    + (1 - near_weight) * score_leads(error[:, prefix:])
                )
            else:
                main = score_leads(error[:, :prefix])
                if fit_tail:
                    main = main + score_leads(error[:, prefix:])
            loss = main + SETTINGS["reference_weight"] * F.smooth_l1_loss(
                reference[:, :prefix], z[:, :prefix]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        schedule.step()
        model.eval()
        scores = validation(model, data, val, history, prefix, fit_tail)
        if near_history is not None:
            scores["prefix_mae"] = validation(model, data, val, near_history, prefix, False)[
                "prefix_mae"
            ]
        records.append({"epoch": epoch, **scores})
        if not np.isfinite(scores["prefix_mae"]):
            raise ValueError("Non-finite validation MAE")
        if scores["prefix_mae"] < best_score - 1e-6:
            best_score, best_epoch = scores["prefix_mae"], epoch
            chosen = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
    model.load_state_dict(chosen)
    return {
        "epoch": best_epoch,
        "validation": records,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


@torch.inference_mode()
def evaluate(model, data, origins, history, cutoff, scale, prefix, scope):
    outputs, targets = [], []
    for start in range(0, len(origins), SETTINGS["batch"]):
        x, z, y = data.tensors(origins[start : start + SETTINGS["batch"]])
        point, _ = forecast(model, x[:, -history:], z)
        outputs.append(point.cpu().numpy())
        targets.append(y.cpu().numpy())
    forecasted, truth = np.concatenate(outputs), np.concatenate(targets)
    stripes = {scope: slice(None)}
    if scope == "long":
        stripes.update(long_prefix=slice(0, prefix), long_tail=slice(prefix, None))
    rows = []
    for label, sl in stripes.items():
        point, target = forecasted[:, sl], truth[:, sl]
        error = (point - target).astype(np.float64)
        average = error.mean(axis=1, keepdims=True)
        rows.append(
            {
                "scope": label,
                "windows": len(point),
                **metrics(error, scale),
                **turn_metrics(target, point, cutoff),
                "window_level_mse": float((average**2).mean()),
                "centered_shape_mse": float(((error - average) ** 2).mean()),
            }
        )
    return rows


@torch.inference_mode()
def audit_prefix(model, data, origins, history, prefix):
    x, z, _ = data.tensors(origins[:32])
    x = x[:, -history:]
    full, _ = forecast(model, x, z)
    cropped, _ = forecast(model, x, z[:, :prefix].contiguous())
    edited = z.clone()
    edited[:, prefix:] += 2.0
    perturbed, _ = forecast(model, x, edited)
    torch.testing.assert_close(full[:, :prefix], cropped, atol=2e-5, rtol=1e-6)
    torch.testing.assert_close(full[:, :prefix], perturbed[:, :prefix], atol=2e-5, rtol=1e-6)
    return {
        "crop_max_difference": float((full[:, :prefix] - cropped).abs().max()),
        "tail_edit_max_difference": float((full[:, :prefix] - perturbed[:, :prefix]).abs().max()),
    }


def experiment(
    pair, output, device, seed, arms=ARMS, model_factory=None, segment_score=score_leads
):
    short, long = pair
    dataset, hshort, prefix = short[:3]
    _, hlong, horizon = long[:3]
    path = output / f"seed_{seed}" / dataset
    path.mkdir(parents=True, exist_ok=True)
    if (path / "complete.json").exists():
        return
    s, l = load_reproduction(short), load_reproduction(long)
    if (s.train_end, s.test_start, s.exog_columns) != (l.train_end, l.test_start, l.exog_columns):
        raise ValueError(f"Unofficial split mismatch between paired horizons for {dataset}")
    np.testing.assert_allclose(s.values, l.values, rtol=0, atol=1e-7)
    batches = data_batches(l.values, hlong, horizon, device)
    short_batches = data_batches(l.values, hlong, prefix, device)
    train = sample_origins(np.arange(hlong, l.train_end - horizon + 1), SETTINGS["fit_windows"])
    val = sample_origins(l.origins(l.train_end, l.test_start), SETTINGS["validation_windows"])
    short_test = s.origins(s.test_start, len(s.values))
    long_test = l.origins(l.test_start, len(l.values))
    assert train[0] - hlong >= 0 and train[-1] + horizon <= l.train_end
    assert val[0] >= l.train_end and val[-1] + horizon <= l.test_start
    cutoff, _ = target_turns(l.values, l.train_end)
    config = {
        "history": hlong,
        "horizon": horizon,
        "series": l.values.shape[1],
        "period": step_period(dataset),
    }
    reports, clean = {}, []
    for arm, (context, objective) in arms.items():
        history = hshort if context == "short" else hlong
        near_history = hshort if context == "paired" else None
        torch.manual_seed(seed)
        model = (
            EditableStateModel(**config, mode="state_trend")
            if model_factory is None
            else model_factory(arm, config)
        ).to(device)
        target = path / f"{arm}.pt"
        if target.exists():
            item = torch.load(target, map_location="cpu", weights_only=True)
            assert item["settings"] == SETTINGS and item["config"] == config
            model.load_state_dict(item["weights"])
            report = item["report"]
        else:
            report = fit(
                model,
                batches,
                train,
                val,
                history,
                prefix,
                objective,
                seed,
                near_history=near_history,
                segment_score=segment_score,
            )
            if near_history is not None:
                report["near_history"] = near_history
            emit(
                target,
                {
                    "config": config,
                    "history": history,
                    "prefix": prefix,
                    "settings": SETTINGS,
                    "report": report,
                    "weights": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
            )
        model.eval()
        audits = audit_prefix(model, batches, long_test, history, prefix)
        reports[arm] = {**report, **audits}
        rows = evaluate(
            model,
            short_batches,
            short_test,
            near_history or history,
            cutoff,
            s.scale,
            prefix,
            "short",
        )
        if objective != "prefix":
            rows.extend(
                evaluate(model, batches, long_test, history, cutoff, l.scale, prefix, "long")
            )
        clean.extend(
            {
                "dataset": dataset,
                "arm": arm,
                "seed": seed,
                "history": (near_history or history) if row["scope"] == "short" else history,
                "prefix": prefix,
                "horizon": horizon,
                **row,
            }
            for row in rows
        )
        print(
            dataset,
            seed,
            arm,
            report["epoch"],
            {r["scope"]: round(r["mae_norm"], 6) for r in rows},
            flush=True,
        )
    metadata = {
        "train_windows": len(train),
        "validation_windows": len(val),
        "short_test_windows": len(short_test),
        "long_test_windows": len(long_test),
    }
    save_report(
        path, {"device": str(device), "counts": metadata, "models": reports, "clean": clean}
    )
    print(dataset, seed, "complete", flush=True)

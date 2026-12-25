"""Run selected experiments, evaluate complete rolling windows and aggregate errors."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_official_suite as dag
import retrain_stere as base
import retrain_stere_heads as h
from ts_benchmark.baselines.trajectory.separated_motion import LevelShapeDecoder

v = h.v
METRICS = ["mae_norm", "mse_norm", "within_2_turn_f1", "level_mse", "shape_mse"]
OUTPUT = Path("artifacts/course")
RULES = ("point", "total", "split", "toward")


@torch.inference_mode()
def replay(pair, seed, device, models):
    """Compute the same window-level measures for DAG and the decoder controls."""
    rows = []
    for job, scope in zip(pair, ("short", "long")):
        name, history, horizon = job[:3]
        src = v.ev.load_reproduction(job)
        origins = src.origins(src.test_start, len(src.values))
        batch = v.ev.data_batches(src.values, history, horizon, device)
        cutoff, turns = v.ev.target_turns(src.values, src.train_end)
        truth = turns[origins[:, None] + np.arange(horizon)]
        truth[:, -1] = 0
        if models is None:
            model = src.dag.to(device).eval()
        blocks = []
        for i in range(0, len(origins), 128):
            x, z, y = batch.tensors(origins[i : i + 128])
            if models is None:
                preds = [model(x, z)[0][:, :, 0]]
            else:
                core, nets = models
                state = v.cache.states(core, x, z)
                preds = [net(state, x, z, core[1]) for net in nets]
            blocks.append([a.cpu().numpy() for a in [y, x[:, -7:, 0], *preds]])
        y, tail, *preds = [np.concatenate(arrays) for arrays in zip(*blocks)]
        labels = ["DAG"] if models is None else RULES
        for arm, p in zip(labels, preds):
            if p.shape != y.shape or not np.isfinite(p).all():
                raise ValueError((arm, name, scope))
            row = v.ev.metrics(
                p,
                dict(y=y, tail=tail, turn=truth),
                cutoff,
                dict(dataset=name, seed=seed, scope=scope, arm=arm),
            )
            rows.append(dict(row, windows=len(origins), history=history, horizon=horizon))
    return rows


def train_cell(pair, seed, arm, device):
    root = h.ROOT / arm
    suffix = Path(f"seed_{seed}") / pair[0][0]
    print("Training/resuming", arm, suffix, flush=True)
    base.fit_base(pair, seed, device, root)
    h.work(pair, seed, device, arm, root, suffix)
    rows = json.loads((root / "test" / suffix / "complete.json").read_text())["clean"]
    if {r["scope"] for r in rows} != {"short", "long"} or len(rows) != 2:
        raise ValueError(f"Incomplete results for {arm} {suffix}")
    return [dict(r, arm=arm) for r in rows]


def decoder_control(pair, seed, device):
    """Fit matched heads using the ABC upstream states. Never overwrite its weights."""
    h.configure(h.ROOT / "ABC", "ABC")
    path = Path("artifacts/decoder_control") / f"seed_{seed}" / pair[0][0]
    path.mkdir(parents=True, exist_ok=True)
    if not (path / "complete.json").is_file():
        previous = v.train.MODES
        try:
            v.train.MODES = RULES[:3]
            v.train.train(pair, seed, device, path)
        finally:
            v.train.MODES = previous
    core, clock, head, tilt, _, nets, _, _, bias = v.train.upstream(pair, seed, device)
    params = torch.load(path / "evolution.pt", map_location="cpu", weights_only=True)["weights"]
    decoders = []
    for rule in RULES:
        mode = "split" if rule == "toward" else rule
        layer = v.train.Evolution(mode)
        layer.load_state_dict(params[mode])
        net = LevelShapeDecoder(
            clock,
            head,
            tilt,
            nets["generate"],
            nets["dual"],
            bias["local_dual"],
            layer,
            update="toward" if rule == "toward" else "split",
        )
        decoders.append(net.eval().to(device))
    return replay(pair, seed, device, (core, decoders))


def summarize(rows, path):
    """Average seed-wise metrics within a dataset, then weight datasets equally."""
    frame = pd.DataFrame(rows)
    idx = ["dataset", "scope", "arm"]
    if frame.duplicated(idx + ["seed"]).any() or not np.isfinite(frame[METRICS].values).all():
        raise ValueError("Duplicate or invalid results")
    if frame.groupby(["dataset", "scope"]).windows.nunique().max() != 1:
        raise ValueError("Test windows differ between methods")
    if frame.groupby(["scope", "arm"]).dataset.nunique().min() != frame.dataset.nunique():
        raise ValueError("Incomplete dataset coverage")
    path.mkdir(parents=True, exist_ok=True)
    frame.sort_values(idx + ["seed"]).to_csv(path / "runs.csv", index=False)
    per_seed = frame.groupby(["scope", "arm", "seed"])[METRICS].mean()
    per_seed.to_csv(path / "per_seed_macro.csv")
    means = frame.groupby(idx)[METRICS].mean()
    means.join(frame.groupby(idx)[METRICS].std().add_suffix("_std")).to_csv(path / "datasets.csv")
    both = means.groupby(level=["dataset", "arm"]).mean().reset_index()
    both["scope"] = "both"
    full = pd.concat([means.reset_index(), both], ignore_index=True)
    macro = full.groupby(["scope", "arm"])[METRICS].mean()
    combined = per_seed.groupby(level=["arm", "seed"]).mean().reset_index()
    combined["scope"] = "both"
    seed_rows = pd.concat([per_seed.reset_index(), combined], ignore_index=True)
    std = seed_rows.groupby(["scope", "arm"])[METRICS].std().add_suffix("_std")
    macro.join(std).to_csv(path / "macro.csv")
    table = pd.concat([full, macro.reset_index().assign(dataset="MACRO")], ignore_index=True)
    keys = ["dataset", "scope"]
    for k in ("mae_norm", "mse_norm"):
        ref = table[table.arm == "DAG"].set_index(keys)[k]
        table["dag_" + k] = ref.reindex(pd.MultiIndex.from_frame(table[keys])).to_numpy()
        table[k + "_gain_pct"] = 100 * (1 - table[k] / table["dag_" + k])
    table.sort_values(keys + ["arm"]).to_csv(path / "comparison.csv", index=False)
    print(macro.to_string(), "\nResults:", path, flush=True)
    if set(h.ARMS).issubset(frame.arm.unique()):
        paired_bootstrap(means, path)


def paired_bootstrap(means, path):
    rows = []
    n = len(means.index.unique("dataset"))
    draws = np.random.default_rng(20261225).integers(n, size=(20000, n))
    for scope in ("short", "long"):
        data = means.xs(scope, level="scope")
        # All twelve one-module additions, plus the full-model contrast.
        for src, dst in (
            ("base", "A"), ("A", "AB"), ("AB", "ABC"), ("base", "ABC"),
            ("AC", "ABC"), ("BC", "ABC"), ("base", "B"), ("base", "C"),
            ("A", "AC"), ("B", "BC"), ("B", "AB"), ("C", "AC"), ("C", "BC"),
        ):
            before = data.xs(src, level="arm")
            after = data.xs(dst, level="arm")
            if not before.index.equals(after.index):
                raise ValueError("Unmatched datasets")
            for k in METRICS:
                gain = (before[k] - after[k]) * (-1 if k.endswith("f1") else 1)
                lo, hi = np.quantile(gain.to_numpy()[draws].mean(axis=1), [0.025, 0.975])
                baseline = before[k].mean()
                rows.append(
                    dict(
                        scope=scope,
                        prev=src,
                        arm=dst,
                        metric=k,
                        gain=gain.mean(),
                        pct=100 * gain.mean() / baseline if baseline else np.nan,
                        wins=int((gain > 0).sum()),
                        lo=lo,
                        hi=hi,
                        losses=" ".join(gain.index[gain < 0]),
                    )
                )
    pd.DataFrame(rows).to_csv(path / "paired.csv", index=False)


def run(args, pairs, seeds, device):
    task = args.task
    names = [p[0][0] for p in pairs]
    tag = "all12" if len(names) == 12 else "-".join(names)
    dest = OUTPUT / task / (tag if task == "dag" else tag + "_" + "-".join(map(str, seeds)))
    dag.WEIGHTS_DIR = args.weights
    rows = []
    for pair in pairs:
        if task != "evaluate":
            for job in pair:
                dag.run_job(job, 0 if device.type == "cuda" else None, args.threads)
        rows.extend(replay(pair, 2021, device, None))
        if task == "dag":
            continue
        for seed in seeds:
            if task == "evaluate":
                root = args.weights / "STERE" if args.weights else h.ROOT / "ABC"
                h.configure(root, "ABC")
                path = dest / "replay" / f"seed_{seed}" / pair[0][0]
                path.mkdir(parents=True, exist_ok=True)
                v.score(pair, seed, device, path)
                info = json.loads((path / "complete.json").read_text())
                rows.extend(dict(r, arm="ABC") for r in info["clean"])
            else:
                for arm in h.ARMS if task == "ablation" else ["ABC"]:
                    rows.extend(train_cell(pair, seed, arm, device))
                if task == "decoder":
                    rows.extend(decoder_control(pair, seed, device))
    summarize(rows, dest)

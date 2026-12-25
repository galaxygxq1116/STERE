import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train_horizon_alignment import (
    emit,
    load_reproduction,
    data_batches,
    sample_origins,
    SETTINGS,
    step_period,
    save_report,
)
from train_level_shape import OUT as BASE, build
from ts_benchmark.baselines.trajectory.selective_level import SelectiveLevel

OUT = Path("artifacts/dag_selective_level/official_w_future_v1")
LEVELS = (0.40, 0.50, 0.60)
EPOCHS = 12


def create(pair, seed, device, trained=False):
    name = pair[0][0]
    d = load_reproduction(pair[1])
    suffix = Path(f"seed_{seed}") / name
    file = OUT / suffix / "state.pt" if trained else BASE / "loss" / suffix / "loss.pt"
    ckpt = torch.load(file, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    assert ckpt["settings"] == SETTINGS
    torch.manual_seed(seed)
    base = build("loss", cfg)
    if not trained:
        base.load_state_dict(ckpt["weights"])
    model = SelectiveLevel(base, d.values[: d.train_end, 1:], step_period(name))
    if trained:
        model.load_state_dict(ckpt["weights"])
    return model.eval().to(device), d, cfg


def fit_jump(net, training):
    # Balanced pairs of large natural changes and randomized artificial onsets.
    # Each training event is indexed at the onset; no post-onset values are used.
    p = net.monitor.period
    t = torch.arange(p + 1, len(training), device=training.device)
    dx = (training[t] - training[t - 1]).abs()
    examples = []
    for c in range(dx.shape[1]):
        pool = t[dx[:, c] >= torch.quantile(dx[:, c], 0.99)]
        real = pool[torch.randint(len(pool), (2048,), device=t.device)]
        synth = t[torch.randint(len(t), (2048,), device=t.device)]
        idx = torch.cat([real, synth])
        post = training[idx].clone()
        u = torch.rand(len(synth), device=t.device)
        sign = 2 * (torch.rand_like(u) > 0.5).float() - 1
        post[len(real) :, c] += sign * (0.65 + 3.85 * u)
        features = net.features(
            training[idx - 1],
            post,
            training[idx - p] - training[idx - p - 1],
            training[idx - 1] - training[idx - 2],
        )[:, c]
        label = torch.cat([u * 0, u * 0 + 1])
        examples.append(torch.cat([features, label[:, None]], 1))
    data = torch.cat(examples)
    opt = torch.optim.AdamW(net.onset.parameters(), lr=0.009)
    for _ in range(220):
        b = data[torch.randint(len(data), (512,), device=data.device)]
        loss = F.binary_cross_entropy_with_logits(net.onset(b[:, :-1])[:, 0], b[:, -1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return float(loss.detach())


@torch.no_grad()
def cache(model, data, origins, horizon, history):
    rows = []
    for i in range(0, len(origins), 128):
        x, z, y = data.tensors(origins[i : i + 128])
        point, features = model.features(x[:, -history:], z[:, :horizon])
        rows.append((features, y[:, :horizon] - point))
    return tuple(torch.cat(group) for group in zip(*rows))


def loss_fn(model, items, levels, idx):
    x, r = items
    if idx is not None:
        x, r = x[idx], r[idx]
    error = r.unsqueeze(-1) - model.quantiles(x)
    return torch.maximum(error * levels, error * (levels - 1)).mean()


def fit(pair, seed, device, folder):
    model, d, cfg = create(pair, seed, device)
    horizons = [j[2] for j in pair]
    history = [j[1] for j in pair]
    data = data_batches(d.values, history[-1], horizons[-1], device)
    train = sample_origins(
        np.arange(history[-1], d.train_end - horizons[-1] + 1), SETTINGS["fit_windows"]
    )
    val = sample_origins(d.origins(d.train_end, d.test_start), SETTINGS["validation_windows"])
    assert (
        train[-1] + horizons[-1] <= d.train_end <= val[0] and val[-1] + horizons[-1] <= d.test_start
    )
    pre = json.loads((BASE / "loss" / f"seed_{seed}" / pair[0][0] / "complete.json").read_text())
    assert pre["counts"]["train_windows"] == len(train) and pre["counts"][
        "validation_windows"
    ] == len(val)
    jump_loss = fit_jump(model.jump, data.values[: d.train_end, 1:])
    trainset = [cache(model, data, train, h, n) for h, n in zip(horizons, history)]
    valset = [cache(model, data, val, h, n) for h, n in zip(horizons, history)]
    levels = data.values.new_tensor(LEVELS)
    opt = torch.optim.AdamW(model.displacement.parameters(), lr=0.002, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    best = np.inf
    log = []
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(train.size)
        for i in range(0, len(order), 128):
            idx = torch.as_tensor(order[i : i + 128], device=device)
            loss = sum(loss_fn(model, t, levels, idx) for t in trainset) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.displacement.parameters(), 2.0)
            opt.step()
        with torch.no_grad():
            scores = [float(loss_fn(model, t, levels, None)) for t in valset]
        assert np.isfinite(scores).all()
        log.append(scores)
        if np.mean(scores) < best:
            best = np.mean(scores)
            chosen = epoch
            state = copy.deepcopy(model.displacement.state_dict())
    model.displacement.load_state_dict(state)
    with torch.no_grad():
        x, z, y = data.tensors(val[:24])
        a = model(x, z)[0][:, : horizons[0]]
        z2 = z.clone()
        z2[:, horizons[0] :] += 3
        diffs = []
        for alt in (z[:, : horizons[0]], z2):
            b = model(x, alt)[0][:, : horizons[0]]
            torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-6)
            diffs.append(float((a - b).abs().max()))
        q = model.quantiles(model.features(x, z)[1])
        med, sel = model.updates(q)
        assert (q.diff(dim=-1) >= 0).all() and (sel.abs() <= med.abs() + 1e-7).all()
    emit(
        folder / "state.pt",
        dict(
            settings=SETTINGS,
            config=cfg,
            weights={k: v.cpu() for k, v in model.state_dict().items()},
        ),
    )
    save_report(
        folder,
        dict(
            seed=seed,
            dataset=pair[0][0],
            device=str(device),
            counts=pre["counts"],
            epoch=chosen,
            log=log,
            jump_loss=jump_loss,
            levels=LEVELS,
            prefix_max=max(diffs),
            total=sum(p.numel() for p in model.parameters()),
            trained=sum(p.numel() for p in model.parameters() if p.requires_grad),
        ),
    )

import copy
import numpy as np
import torch
from fit_utility_teacher import OUT, fold, emit, save_report, data_batches, step_period
from train_selective_level import create
from ts_benchmark.baselines.trajectory.conditional_utility import CandidateChanges, Utility

MODES = ("exo", "state")
MARGINS = (0.0, 0.01, 0.025, 0.05, 0.10, 0.2, 2.0)
EPOCHS = 24


def load_base(pair, seed, device):
    core, d, cfg = create(pair, seed, device, True)
    return core.eval(), CandidateChanges(d.values[: d.train_end, 1:], cfg["period"]).to(device), d


@torch.no_grad()
def cases(
    model,
    changes,
    values,
    job,
    start,
    stop,
    size,
    device,
    rng,
    *,
    exposure=None,
    alternatives=None,
    extra_features=None,
):
    """One isolated intervention per sample. Observe all three local MAEs."""
    _, h, n = job[:3]
    batch = data_batches(values, h, n, device)
    # Draw forecast origins and event positions without accessing targets.
    ids = rng.integers(start, stop - n + 1, size=size * 2)
    assert min(ids) >= h and max(ids) + n <= stop
    rows = []
    for k in range(0, len(ids), 128):
        x, z, y = batch.tensors(ids[k : k + 128])
        b = torch.arange(len(z), device=device)
        t = torch.as_tensor(rng.integers(0, n - 3, size=len(b)), device=device)
        c = torch.as_tensor(rng.integers(0, z.shape[2], size=len(b)), device=device)
        synth = b % 2 == 1
        magnitude = torch.as_tensor(
            rng.uniform(0.65, 4.5, size=len(b)) * rng.choice([-1, 1], len(b)),
            device=device,
            dtype=z.dtype,
        )
        duration = torch.as_tensor(rng.integers(1, 9, size=len(b)), device=device)
        age = torch.arange(n, device=device)[None] - t[:, None]
        z[b, :, c] += ((age >= 0) & (age < duration[:, None]) & synth[:, None]) * magnitude[:, None]
        ok, last, offset = changes(x, z)
        ok[:, n - 3 :] = False
        # Pick one naturally occurring candidate in an uncorrupted input.
        scores = torch.rand_like(z).masked_fill(~ok, -1).flatten(1)
        flat = scores.argmax(1)
        t = torch.where(synth, t, flat // z.shape[-1])
        c = torch.where(synth, c, flat % z.shape[-1])
        valid = ok[b, t, c]
        if not valid.any():
            continue
        x, z, y, t, c, last, offset, synth = [
            a[valid] for a in (x, z, y, t, c, last, offset, synth)
        ]
        b = torch.arange(len(t), device=device)
        idx = torch.stack([b, t, c], 1)
        remove = (
            offset
            * (last == t[:, None, None] + 1)
            * (torch.arange(z.shape[2], device=device)[None, None, :] == c[:, None, None])
        )
        # Optional prior decisions affect the forecast and the state at t.
        # Keep the exogenous decision features on the observed input.
        actual = z if exposure is None else exposure(x, z, t)
        raw = model(x, actual, evidence="raw")[0][:, :, 0]
        exo, state, ch = changes.features(x, z, raw, idx)
        if extra_features is not None:
            extra = extra_features(model, changes, x, z, offset, idx, y)
            state = torch.cat([state, extra], dim=1)
        costs = []
        region = torch.arange(n, device=device)[None] - t[:, None]
        region = (region >= 0) & (region < 6)
        if alternatives is None:
            paths = (actual, actual - 0.5 * remove, actual - remove)
        else:
            paths = alternatives(changes, actual, last, offset, idx)
        for j, path in enumerate(paths):
            p = raw if j == 0 else model(x, path, evidence="raw")[0][:, :, 0]
            costs.append(((p - y).abs() * region).sum(1) / region.sum(1))
        if alternatives is not None:
            # Exact area matching when the six-step response is uncensored.
            end = (t + 5).clamp_max(n - 1)
            costs.append(((t + 5 < n) & (last[b, end, c] == t + 1)).to(z.dtype))
        rows.append((exo, state, ch, torch.stack(costs, 1), synth))
    exo, state, ch, costs, synth = (torch.cat(g) for g in zip(*rows))
    take = torch.cat([(synth == v).nonzero().flatten()[: size // 2] for v in (False, True)])
    assert len(take) > 0 and torch.isfinite(costs).all()
    return tuple(v[take] for v in (exo, state, ch, costs, synth))


def join(groups):
    return tuple(torch.cat(g) for g in zip(*groups))


def risk_weights(costs, synth):
    # Natural and corrupted events contribute 90% and 10% respectively.
    return torch.where(synth, 0.1 / synth.sum().clamp_min(1), 0.9 / (~synth).sum().clamp_min(1))


def fit(model, tr, va, seed):
    x, s, c, costs, synth = tr
    gain = (costs[:, :1] - costs[:, 1:]) / (0.05 + costs[:, :1] + costs[:, 1:])
    weight = risk_weights(costs, synth) * len(costs)
    vx, vs, vc, vl, corrupt = va
    vw = risk_weights(vl, corrupt)
    margins = x.new_tensor(MARGINS)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    best = float("inf")
    rng = np.random.default_rng(seed)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(len(c))
        for i in range(0, len(order), 128):
            a = torch.as_tensor(order[i : i + 128], device=x.device)
            pred = model(x[a], s[a], c[a])
            loss = ((pred - gain[a]).square().mean(1) * weight[a]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            model.eval()
            score, act = model(vx, vs, vc).max(1)
            choice = (score[:, None] > margins[None]).long() * (act[:, None] + 1)
            risk = (vl.gather(1, choice) * vw[:, None]).sum(0)
            value, j = risk.min(0)
            if float(value) < best:
                best = float(value)
                margin = MARGINS[int(j)]
                step = epoch
                selected = copy.deepcopy(model.state_dict())
    model.load_state_dict(selected)
    model.eval()
    return dict(
        margin=margin,
        epoch=step,
        validation=best,
        parameters=sum(p.numel() for p in model.parameters()),
    )


@torch.no_grad()
def event_scores(models, settings, events, seed):
    x, s, c, loss, synth = events
    choice = {a: models[a].choose((x, s, c), settings[a]["margin"]) for a in MODES}
    # A within-channel permutation preserves covariates and gate weights.
    shuffled = s.clone()
    for flag in (False, True):
        for ch in c.unique():
            ix = ((c == ch) & (synth == flag)).nonzero().flatten()
            if len(ix) > 1:
                shuffled[ix] = s[ix.roll(1)]
    choice["shuffle"] = models["state"].choose((x, shuffled, c), settings["state"]["margin"])
    choice.update(keep=c * 0, half=c * 0 + 1, remove=c * 0 + 2, oracle=loss.argmin(1))
    rows = []
    for flag, kind in [(False, "natural"), (True, "injected")]:
        mask = synth == flag
        if not mask.any():
            continue
        v = loss[mask]
        informative = (v.max(1).values - v.min(1).values) > 1e-5
        for a, actions in choice.items():
            action = actions[mask]
            risk = v.gather(1, action[:, None])[:, 0]
            rows.append(
                dict(
                    kind=kind,
                    arm=a,
                    n=int(mask.sum()),
                    mae=float(risk.mean()),
                    keep=float((action == 0).float().mean()),
                    half=float((action == 1).float().mean()),
                    remove=float((action == 2).float().mean()),
                    regret=float((risk - v.min(1).values).mean()),
                    changed_vs_state=float((action != choice["state"][mask]).float().mean()),
                    wins=float((risk + 1e-5 < v[:, 0]).float().mean()),
                    harms=float((risk > v[:, 0] + 1e-5).float().mean()),
                    informative=int(informative.sum()),
                )
            )
    return rows


def run(pair, seed, device, folder):
    name = pair[0][0]
    teacher, v, end, start = fold(pair, seed, device)
    path = OUT / "teacher" / f"seed_{seed}" / name / "teacher.pt"
    teacher.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
    teacher.eval()
    cand = CandidateChanges(v[:end, 1:], step_period(name)).to(device)
    core, changes, d = load_base(pair, seed, device)
    sets = {}
    count = {}
    for label, net, gen, values, lo, hi, size, offset in [
        ("train", teacher, cand, v, start, len(v), 1024, 10),
        ("val", core, changes, d.values, d.train_end, d.test_start, 384, 20),
    ]:
        torch.manual_seed(seed + offset)
        rng = np.random.default_rng(seed + offset)
        parts = [cases(net, gen, values, j, lo, hi, size, device, rng) for j in pair]
        sets[label] = join(parts)
        count[label] = [[int((~part[4]).sum()), int(part[4].sum())] for part in parts]
    models, settings = {}, {}
    for a in MODES:
        torch.manual_seed(seed)
        models[a] = Utility(len(d.exog_columns), a == "state").to(device)
        settings[a] = fit(models[a], sets["train"], sets["val"], seed)
    assert settings["exo"]["parameters"] == settings["state"]["parameters"]
    # No test window is read for scoring until after selecting both gates.
    emit(
        folder / "utility.pt",
        dict(
            settings=settings,
            weights={a: {k: t.cpu() for k, t in m.state_dict().items()} for a, m in models.items()},
        ),
    )
    torch.manual_seed(seed + 30)
    rng = np.random.default_rng(seed + 30)
    rows = []
    for j, scope in zip(pair, ("short", "long")):
        sample = cases(core, changes, d.values, j, d.test_start, len(d.values), 768, device, rng)
        for row in event_scores(models, settings, sample, seed):
            rows.append(dict(dataset=name, seed=seed, scope=scope, **row))
    save_report(
        folder,
        dict(
            dataset=name,
            device=str(device),
            seed=seed,
            counts=count,
            settings=settings,
            events=rows,
        ),
    )

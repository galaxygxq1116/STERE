from train_release_value import (
    torch,
    np,
    Path,
    load,
    read,
    prepare,
    split,
    teacher,
    emit,
    save_report,
    load_reproduction,
    data_batches,
    clock_for,
    ALPHAS,
)
from ts_benchmark.baselines.trajectory.local_evolution import MODES, context, LocalResponse

ROOT = Path("artifacts/dag_local_evolution/official_w_future_v1")


@torch.no_grad()
def design(model, batch):
    parts = []
    for start in range(0, len(batch[0]), 128):
        d = [v[start : start + 128] for v in batch]
        parts.append((*context(model, d[:8]), d[8]))
    return tuple(torch.cat(v) for v in zip(*parts))


LAGS = (1, 3, 7)


def local_loss(error):
    # Compare displacements at three scales. Offsets cancel exactly.
    return sum((error[:, k:] - error[:, :-k]).abs().mean() for k in LAGS) / len(LAGS)


def objective(head, data):
    ref, flow, q, f, y = data
    response, _, _ = head(q, f)
    err = ref + response - y
    scale = q.abs().mean().clamp_min(1e-5)
    if head.mode.endswith("_point"):
        loss = err.abs().mean()
    elif head.mode.endswith("_local"):
        loss = local_loss(err)
    else:
        loss = 0.5 * (err.abs().mean() + local_loss(err))
    return loss / scale


def fit(groups, mode, channels, seed, device):
    torch.manual_seed(seed + 101)
    net = LocalResponse(channels, mode).to(device)
    rng = np.random.default_rng(seed + 100)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.005)
    for _ in range(70):
        opt.zero_grad(set_to_none=True)
        for tr, _ in groups:
            ix = torch.as_tensor(rng.integers(len(tr[0]), size=96), device=device)
            (0.5 * objective(net, [v[ix] for v in tr])).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    log = []
    with torch.no_grad():
        for _, va in groups:
            ref, flow, q, f, y = va
            change = net(q, f)[0] - flow
            log.append(
                [float((ref + flow + alpha * change - y).abs().double().mean()) for alpha in ALPHAS]
            )
    assert np.isfinite(log).all()
    best = ALPHAS[np.argmin(np.mean(log, axis=0))]
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, dict(
        alpha=best, log=log, parameters=sum(p.numel() for p in net.parameters())
    )


def train(pair, seed, device, dest):
    gen = load(pair, seed, device)[1]
    raw = []
    for j, s in zip(pair, ("short", "long")):
        d = read("policy", j[0], seed, s)
        obj = load_reproduction(j)
        batch = data_batches(obj.values, *j[1:3], device)
        raw.append([prepare(d, batch, gen, ix, device) for ix in split(d)])
    channels = len(obj.exog_columns)
    model = teacher(raw, channels, seed, device)
    sizes = [[len(v[0]) for v in part] for part in raw]
    groups = [(design(model, tr), design(model, va)) for _, tr, va in raw]
    del raw, model
    weights, settings = {}, {}
    for k in MODES:
        weights[k], settings[k] = fit(groups, k, channels, seed, device)
    emit(
        dest / "evolution.pt",
        dict(
            weights=weights, channels=channels, alpha={k: v["alpha"] for k, v in settings.items()}
        ),
    )
    save_report(
        dest,
        dict(dataset=pair[0][0], seed=seed, device=str(device), settings=settings, sizes=sizes),
    )

from pathlib import Path
from settle_turn_generation import (
    torch,
    np,
    restore as upstream,
    load_reproduction,
    data_batches,
    split,
    read,
    tensorize,
    save_report,
)
from train_turn_revision import emit
from ts_benchmark.baselines.trajectory.separated_motion import (
    Evolution,
    MODES,
    prepare,
    trailing,
    F,
)

ROOT = Path("artifacts/dag_separated_motion/official_w_future_v1")


@torch.no_grad()
def samples(bundle, j, s, seed, device):
    core, clock, head, tilt, _, nets, _, _, bias = bundle
    src = load_reproduction(j)
    batch = data_batches(src.values, *j[1:3], device)
    d = read("policy", j[0], seed, s)
    ids = split(d)[2]
    assert d["origin"][ids].max() + j[2] <= src.test_start
    seq = []
    for i in range(0, len(ids), 96):
        ix = ids[i : i + 96]
        x, z, y = batch.tensors(d["origin"][ix])
        torch.testing.assert_close(y, torch.as_tensor(d["y"][ix], device=device))
        dc = tensorize(d, ix, device)
        b, l, h, flow, inp = prepare(
            clock, head, tilt, nets["generate"], nets["dual"], bias["local_dual"], dc, x, z, core[1]
        )
        diff = y - b
        low = trailing(diff, 4)
        seq.append((l, h, flow, inp, diff, low, diff - low))
    return tuple(torch.cat(v) for v in zip(*seq))


def objective(net, batch, cut):
    l, h, flow, inp, res, low, high = batch
    level, shape = net.parts(l, h, flow, inp, cut)
    e = (level + shape - res) / cut

    def robust(a):
        return (a.abs() + 0.1 * F.smooth_l1_loss(a, torch.zeros_like(a), reduction="none")).mean()

    traj = robust(e) + 0.2 * robust(e.diff(dim=1))
    separate = robust((level - low) / cut) + robust((shape - high) / cut)
    if net.mode in ("total", "point"):
        return traj
    if net.mode == "separate":
        return separate
    return 0.5 * (traj + separate)


def fit(groups, mode, seed, device, cut):
    torch.manual_seed(seed + 412)
    rng = np.random.default_rng(seed + 321)
    net = Evolution(mode).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.01)
    for it in range(52):
        opt.zero_grad(set_to_none=True)
        for group in groups:
            ids = torch.as_tensor(rng.integers(len(group[0]), size=64), device=device)
            loss = objective(net, [v[ids] for v in group], cut)
            (0.5 * loss).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        train_loss = [float(objective(net, g, cut)) for g in groups]
    assert np.isfinite(train_loss).all()
    return {n: p.detach().cpu() for n, p in net.state_dict().items()}, train_loss


def train(pair, seed, device, dest):
    bundle = upstream(pair, seed, device)
    cut = bundle[5]["generate"].cut.clamp_min(0.01)
    groups = [samples(bundle, j, s, seed, device) for j, s in zip(pair, ("short", "long"))]
    weights, loss = {}, {}
    for mode in MODES:
        weights[mode], loss[mode] = fit(groups, mode, seed, device, cut)
    params = {k: sum(x.numel() for x in v.values()) for k, v in weights.items()}
    assert len(set(params.values())) == 1
    emit(dest / "evolution.pt", dict(weights=weights))
    save_report(
        dest,
        dict(
            dataset=pair[0][0],
            seed=seed,
            device=str(device),
            cut=float(cut),
            sizes=[len(g[0]) for g in groups],
            loss=loss,
            parameters=params,
        ),
    )

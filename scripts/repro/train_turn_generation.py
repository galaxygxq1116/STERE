from train_turn_revision import (
    Path,
    torch,
    np,
    upstream,
    read,
    split,
    save_report,
    emit,
    load_reproduction,
    data_batches,
    F,
    tensorize,
    transport,
    distort,
    states,
)
from train_bidirectional_value import fit as fit_rule, examples, scale
from ts_benchmark.baselines.trajectory.turn_generation import (
    MODES,
    TurnGenerator,
    features,
    decision_inputs,
)

ROOT = Path("artifacts/dag_turn_generation/official_w_future_v1")


@torch.no_grad()
def prepare(bundle, d, batch, ids, device, cut, rng=None):
    core, clock, head, tilt = bundle
    blocks = []
    for i in range(0, len(ids), 96):
        ix = ids[i : i + 96]
        x, z, y = batch.tensors(d["origin"][ix])
        torch.testing.assert_close(y, torch.as_tensor(d["y"][ix], device=device))
        if rng is None:
            dc = tensorize(d, ix, device)
        else:
            z = distort(z, rng)
            dc = states(core, x, z)
        b, f = features(clock, head, tilt, dc, x, z, core[1], cut)
        dy = y.diff(dim=1, prepend=x[:, -1:, 0])
        size = torch.minimum(dy[:, 1:].abs(), dy[:, :-1].abs()) / cut
        turn = (size >= 1) & (dy[:, 1:] * dy[:, :-1] < 0)
        label = turn.float() * dy[:, :-1].sign()
        blocks.append((b, f, y, label, size.clamp_max(6)))
    return tuple(torch.cat(t) for t in zip(*blocks))


def criterion(net, b, f, y, label, mag):
    v, r, p, size, inertia, _ = net.issue(f)
    err = b + transport(v, net.motion) - y
    loss = (err.abs().mean() + 0.35 * err.diff(dim=1).abs().mean()) / net.cut
    if net.mode == "forecast":
        return loss
    pos = label.ne(0).float()
    mask = pos / pos.sum().clamp_min(1.0)
    time = F.binary_cross_entropy_with_logits(r[:, :-1], pos)
    side = F.softplus(-2 * p[:, :-1] * label)
    amplitude = F.smooth_l1_loss(size[:, :-1].log(), mag.clamp_min(1).log(), reduction="none")
    return loss + 0.32 * time + 0.09 * (mask * side).sum() + 0.08 * (mask * amplitude).sum()


def fit_generator(mode, sets, seed, device, cut):
    torch.manual_seed(seed + 4)
    rng = np.random.default_rng(seed + 8)
    model = TurnGenerator(sets[0][0][1].size(-1), mode).to(device)
    f = torch.cat([g[0][1].flatten(0, 1) for g in sets])
    model.mean.copy_(f.mean(0))
    model.std.copy_(f.std(0, unbiased=False).clamp_min(0.04))
    model.cut.fill_(cut)
    opt = torch.optim.AdamW(
        [dict(params=model.net.parameters(), lr=0.006), dict(params=[model.motion], lr=0.018)],
        weight_decay=0.006,
    )
    for it in range(84):
        opt.zero_grad(set_to_none=True)
        for tr, *_ in sets:
            ix = torch.as_tensor(rng.integers(len(tr[0]), size=64), device=device)
            (0.5 * criterion(model, *(a[ix] for a in tr))).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return model.requires_grad_(False).eval()


def decision_data(model, part, cut):
    b, f, y = part[:3]
    issued = model.issue(f)
    a = decision_inputs(f, issued, cut)
    return examples((b, issued[-1], a, a, y, None), model.motion, cut)


def train(pair, seed, device, dest):
    bundle = upstream(pair, seed, device)
    rng = np.random.default_rng(seed + 41)
    sets = []
    for j, s in zip(pair, ("short", "long")):
        d = read("policy", j[0], seed, s)
        ix = split(d)
        src = load_reproduction(j)
        assert int(d["hi"]) <= src.test_start
        cut = float(d["threshold"])
        assert cut > 0
        if sets:
            assert cut == prev
        prev = cut
        batch = data_batches(src.values, *j[1:3], device)
        use = ix[1][np.linspace(0, len(ix[1]) - 1, min(len(ix[1]), 512), dtype=int)]
        sets.append(
            [
                prepare(bundle, d, batch, ids, device, cut, r)
                for ids, r in [(ix[0], None), (use, None), (use, rng), (ix[2], None)]
            ]
        )
    models = {k: fit_generator(k, sets, seed, device, cut) for k in MODES}
    model = models["generate"]
    groups = []
    for _, clean, noisy, val in sets:
        tr = [decision_data(model, v, cut) for v in (clean, noisy)]
        groups.append((tr, scale(tr), decision_data(model, val, cut)))
    rules = {k: fit_rule(groups, seed, device, k) for k in ("path_cost", "dual")}
    rates = []
    scores = []
    with torch.no_grad():
        for (_, _, _, val), (_, _, (e, s, m, _)) in zip(sets, groups):
            b, f, y = val[:3]
            v, r, _, _, _, candidate = model.issue(f)
            log = rules["dual"](e, s)
            gate = log.sigmoid()
            rates.append(float((gate * m).sum() / m.sum().clamp_min(1e-8)))
            grid = []
            for bias in (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0):
                pred = b + transport(candidate * (r + log + bias).sigmoid(), model.motion)
                grid.append(float((pred - y).abs().mean()))
            scores.append(grid)
    bias = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0)[np.mean(scores, axis=0).argmin()]
    rate = float(np.mean(rates))
    assert np.isfinite(scores).all() and 0 <= rate <= 1

    def pack(nets):
        return {k: {j: v.cpu() for j, v in m.state_dict().items()} for k, m in nets.items()}

    emit(dest / "generator.pt", dict(models=pack(models), rules=pack(rules), rate=rate, bias=bias))
    save_report(
        dest,
        dict(
            dataset=pair[0][0],
            seed=seed,
            device=str(device),
            rate=rate,
            bias=bias,
            sizes=[[len(part[0]) for part in g] for g in sets],
            cut=cut,
            validation=scores,
            parameters=sum(t.numel() for t in model.parameters()),
        ),
    )

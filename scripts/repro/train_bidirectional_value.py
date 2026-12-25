from train_turn_revision import (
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
    design,
    transport,
    SPAN,
)
from compare_shock_discrimination import target_turns
from ts_benchmark.baselines.trajectory.bidirectional_value import Decision, TERMS


def event_strength(p):
    d = p.diff(dim=-1)
    a, b = d[..., :-1], d[..., 1:]
    return torch.stack((torch.minimum(a, -b), torch.minimum(-a, b)), -1).relu()


def costs(base, v, y, motion, cut):
    """Local change in losses for one proposal at t. Other proposals stay at 1/2.
    Path steps t..t+5, false centers t-1..t+5, real centers t-3..t+7.
    Read an additional 2 centers on each side for same-type matching.
    Output [batch,time,3,2] retains both sides before aggregation.
    """
    n = y.size(1)
    width = SPAN + 11

    def window(p):
        return F.pad(p, (6, width - 7)).unfold(1, width, 1)

    offset = torch.arange(-6, SPAN + 5, device=v.device)
    at = torch.arange(n, device=v.device)[:, None] + offset
    valid = (at >= 0) & (at < n)
    centers = valid[..., :-2] & valid[..., 2:]
    gain, release, carry = motion.unbind()
    r = 0.85 * carry.sigmoid()
    h = (
        2
        * gain.sigmoid()
        * torch.where(offset == 0, 1.0, (r - release.sigmoid()) * r ** (offset - 1).clamp_min(0))
        * (offset >= 0)
    )
    middle = window(base + 0.5 * transport(v, motion))
    half = 0.5 * v[..., None] * h
    truth = window(y)
    actual = (event_strength(truth) >= cut) & centers[..., None]
    near = actual.unfold(2, 5, 1).any(-1)

    def losses(p):
        err = (p - truth) * valid
        level = err[..., 6 : 6 + SPAN].abs()
        slope = err.diff(dim=2)[..., 5 : 5 + SPAN].abs() * valid[..., 6 : 6 + SPAN]
        score = (event_strength(p) / cut).clamp_max(1.0) * centers[..., None]
        false = score[:, :, 4:-4] * (~near[:, :, 2:-2])
        miss = (1 - score.unfold(2, 5, 1).amax(-1)) * actual[:, :, 2:-2]
        return torch.cat((level, slope), 2), false.flatten(2), miss.flatten(2)

    def both(d):
        return torch.stack((d.relu().sum(-1), (-d).relu().sum(-1)), -1)

    out = [both(a - b) for a, b in zip(losses(middle - half), losses(middle + half))]
    return torch.stack(out, 2) * (v.abs() > 1e-6)[..., None, None]


def examples(group, motion, cut):
    b, v, e, s, y, _ = group
    c = torch.cat([costs(*a, motion, cut) for a in zip(b.split(48), v.split(48), y.split(48))])
    mass = v.abs() * (v.abs() > 1e-6)
    return e, s, mass, c


def scale(tr):
    # Equal aggregate weight to each nonempty family; bounded for rare labels.
    mass = sum(d[2].sum() for d in tr)
    total = sum(d[3].sum((0, 1, 3)) for d in tr)
    return (mass / total.clamp_min(1.0e-7)).clamp_max(100.0)


def labels(cost, scale, mode):
    selected = TERMS[mode]
    z = (cost * scale[None, None, :, None])[:, :, list(selected)].mean(2)
    if mode == "net_cost":
        # Remove conflicting evidence to test if both costs are needed.
        z = z - z.amin(-1, keepdim=True)
    return z


def fit(groups, seed, device, mode):
    torch.manual_seed(seed + 20)
    net = Decision(mode).to(device)
    rng = np.random.default_rng(seed + 30)
    opt = torch.optim.AdamW(net.parameters(), lr=0.015, weight_decay=0.01)
    train = [[(e, s, m, labels(c, sc, mode)) for e, s, m, c in tr] for tr, sc, _ in groups]
    for step in range(80):
        opt.zero_grad(set_to_none=True)
        for pair in train:
            data = pair[step % 2]
            ix = torch.as_tensor(rng.integers(len(data[0]), size=64), device=device)
            e, s, m, z = [a[ix] for a in data]
            log = net.log_cost(e, s)
            # Log-link positive mean, per unit of revision mass.
            loss = (m[..., None] * log.exp() - z * log).sum() / m.sum().clamp_min(0.01)
            (0.5 * loss).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return net.eval()


def train(pair, seed, device, dest):
    bundle = upstream(pair, seed, device)
    core, clock, head, tilt = bundle
    clock.requires_grad_(False)
    rng = np.random.default_rng(seed + 41)
    groups = []
    counts = []
    for j, s in zip(pair, ("short", "long")):
        d = read("policy", j[0], seed, s)
        ix = split(d)
        src = load_reproduction(j)
        assert int(d["hi"]) <= src.test_start
        cut, _ = target_turns(src.values[: src.train_end], src.train_end)
        batch = data_batches(src.values, *j[1:3], device)
        use = ix[1][np.linspace(0, len(ix[1]) - 1, min(len(ix[1]), 512), dtype=int)]
        tr = [
            examples(design(bundle, d, batch, use, device, r), clock.motion, cut)
            for r in (None, rng)
        ]
        val = examples(design(bundle, d, batch, ix[2], device), clock.motion, cut)
        sc = scale(tr)
        groups.append((tr, sc, val))
        counts.append(
            dict(
                scope=s,
                train=len(use),
                val=len(ix[2]),
                cut=cut,
                scale=sc.tolist(),
                costs=sum(t[3].sum((0, 1)) for t in tr).tolist(),
            )
        )
    nets = {k: fit(groups, seed, device, k) for k in TERMS}
    rates = []
    diagnostic = []
    with torch.no_grad():
        for (_, sc, (e, s, m, c)), info in zip(groups, counts):
            mass = m.sum().item()
            if mass <= 1.0e-8:
                continue
            z = labels(c, sc, "dual")
            for k, net in nets.items():
                a = net(e, s).sigmoid()
                rate = float((m * a).sum() / mass)
                if k == "dual":
                    rates.append(rate)
                risk = (z[..., 0] * (1 - a) + z[..., 1] * a).sum()
                uniform = (z[..., 0] * (1 - rate) + z[..., 1] * rate).sum()
                diagnostic.append(
                    dict(
                        scope=info["scope"],
                        arm=k,
                        rate=rate,
                        relative_regret=float((risk - uniform) / z.sum().clamp_min(1e-7)),
                    )
                )
    rate = float(np.mean(rates)) if rates else 0.5
    emit(
        dest / "value.pt",
        dict(
            weights={k: {j: x.cpu() for j, x in v.state_dict().items()} for k, v in nets.items()},
            rate=rate,
            scales=[sc.cpu() for _, sc, _ in groups],
        ),
    )
    save_report(
        dest,
        dict(
            dataset=pair[0][0],
            seed=seed,
            device=str(device),
            rate=rate,
            scopes=len(rates),
            labels=counts,
            validation=diagnostic,
        ),
    )

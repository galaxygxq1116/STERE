from train_evidence_clock import (
    torch,
    np,
    Path,
    EvidenceClock,
    load,
    read,
    prepare,
    loss,
    emit,
    save_report,
    load_reproduction,
    data_batches,
    ROOT as CLOCK,
)

ALPHAS = (0.0, 0.25, 0.5, 1.0)


def split(d):
    lo, hi = int(d["lo"]), int(d["hi"])
    cuts = [lo, lo + (hi - lo) // 3, lo + 2 * (hi - lo) // 3, hi]
    ids = d["origin"]
    n = d["flat"].shape[1]
    out = []
    for start, end, cap in zip(cuts, cuts[1:], (1024, 1024, 512)):
        ok = np.flatnonzero((ids >= start) & (ids + n <= end))
        assert len(ok) > 0
        out.append(ok[np.linspace(0, len(ok) - 1, min(len(ok), cap), dtype=int)])
    assert all(ids[a[-1]] + n <= ids[b[0]] for a, b in zip(out, out[1:]))
    return out


def teacher(groups, channels, seed, device):
    torch.manual_seed(seed)
    net = EvidenceClock(channels, "exo_clock").to(device)
    x = torch.cat([g[0][1].flatten(0, 1) for g in groups])
    net.mean.copy_(x.mean(0))
    net.std.copy_(x.std(0, unbiased=False).clamp_min(0.03))
    opt = torch.optim.AdamW(
        [
            dict(params=net.encode.parameters(), lr=0.006),
            dict(params=[net.motion], lr=0.025),
            dict(params=net.response.parameters(), lr=0.003),
            dict(params=net.clock.parameters(), lr=0.01),
        ],
        weight_decay=0.005,
    )
    rng = np.random.default_rng(seed)
    for _ in range(10 * 7):
        opt.zero_grad(set_to_none=True)
        for tr, _, _ in groups:
            ix = torch.as_tensor(rng.integers(len(tr[0]), size=96), device=device)
            (0.5 * loss(net, [v[ix] for v in tr])).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval()


def clock_for(name, seed, device):
    f = CLOCK / "policy" / f"seed_{seed}" / name / "clock.pt"
    ckpt = torch.load(f, map_location="cpu", weights_only=True)
    net = EvidenceClock(ckpt["channels"], "exo_clock")
    net.load_state_dict(ckpt["weights"]["exo_clock"])
    return net.eval().to(device)

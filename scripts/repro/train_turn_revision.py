from train_response_retirement import (
    Path,
    torch,
    np,
    upstream,
    read,
    tensorize,
    split,
    save_report,
    emit,
    load_reproduction,
    data_batches,
    F,
)
from cache_turn_information import states
from ts_benchmark.baselines.trajectory.turn_revision import SPAN, comparison, kernel, transport


def utility(base, delta, y, motion):
    # Marginal effect of a single signed revision at t, through the exact
    # recurrence up to t+5. Include only within-horizon labels.
    err = base - y
    vel = err.diff(dim=1, prepend=torch.zeros_like(err[:, :1]))
    impact = delta[..., None] * kernel(motion)
    d_impact = impact.diff(dim=2, prepend=torch.zeros_like(impact[..., :1]))
    n = y.shape[1]
    valid = torch.arange(n, device=y.device)[:, None] + torch.arange(SPAN, device=y.device) < n

    def score(e, v):
        a = F.pad(e, (0, SPAN - 1)).unfold(1, SPAN, 1)
        return ((a.abs() - (a + v).abs()) * valid).sum(-1)

    return score(err, impact), score(vel, d_impact)


def distort(z, rng):
    # Random, non-test amplitudes and random positions. No change to labels.
    b, n, c = z.shape
    out = z.clone()
    for _ in range(max(1, n // 20)):
        t = rng.integers(0, n - 1, size=b)
        ch = rng.integers(c, size=b)
        width = rng.integers(1, 6, size=b)
        mag = rng.choice([-1.0, 1.0], size=b) * rng.uniform(0.75, 2.5, size=b)
        i, j = np.nonzero(np.arange(5)[None, :] < width[:, None])
        valid = t[i] + j < n
        i, j = i[valid], j[valid]
        out[i, t[i] + j, ch[i]] += torch.as_tensor(mag[i], device=z.device, dtype=z.dtype)
    return out


@torch.no_grad()
def design(bundle, d, batch, ix, device, rng=None):
    core, clock, head, tilt = bundle
    parts = []
    for i in range(0, len(ix), 96):
        ids = ix[i : i + 96]
        x, z, y = batch.tensors(d["origin"][ids])
        torch.testing.assert_close(y, torch.as_tensor(d["y"][ids], device=device))
        if rng is None:
            st = tensorize(d, ids, device)
        else:
            z = distort(z, rng)
            st = states(core, x, z)
        b, v, exo, state = comparison(clock, head, tilt, st, x, z, core[1])
        level, motion = utility(b, v, y, clock.motion)
        parts.append((b, v, exo, state, y, level + motion))
    return tuple(torch.cat(v) for v in zip(*parts))

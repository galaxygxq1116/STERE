from eval_local_evolution import (
    load_reproduction,
    read,
    torch,
    inputs,
    data_batches,
    context,
    tensorize,
)
from train_release_value import split


def estimate(bundle, pair, seed, device):
    # Fixed parameters are derived solely from the final validation block.
    # Short and long have equal weight; within each, preserve released mass.
    core, clock, nets, _, _ = bundle
    values = []
    for j, s in zip(pair, ("short", "long")):
        d = read("policy", j[0], seed, s)
        batch = data_batches(load_reproduction(j).values, *j[1:3], device)
        ix = split(d)[2]
        stats = torch.zeros(3, dtype=torch.float64, device=device)
        for i in range(0, len(ix), 128):
            ids = ix[i : i + 128]
            x, z, _ = batch.tensors(d["origin"][ids])
            dc = tensorize(d, ids, device)
            _, _, q, f = context(clock, inputs(dc, x, z, core[1]))
            _, g, t = nets["both_local"](q, f)
            w = q.abs()
            stats += torch.stack([v.sum(dtype=torch.float64) for v in (w, w * g, w * g * t)])
        w, m, a = stats.tolist()
        assert w > 0 and m > 0
        values.append((m / w, a / w))
    gain = sum(v[0] for v in values) / 2
    tilt = sum(v[1] for v in values) / (2 * gain)
    return dict(gain=gain, tilt=tilt, by_scope=values, dataset=pair[0][0], seed=seed)

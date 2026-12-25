from pathlib import Path
import numpy as np
import torch
from train_response_transfer import save_report
from eval_timed_release import load, load_reproduction, data_batches, target_turns, BANK

OUT = Path("artifacts/dag_turn_information/official_w_future_v1")


def states(bundle, x, z):
    core, gen, nets, margins = bundle
    raw = core(x, z, evidence="raw")[0][:, :, 0]
    mask, last, off = gen(x, z)
    idx = mask.nonzero()
    feat = gen.features(x, z, raw, idx)
    code = idx.new_tensor(BANK["flat"])[nets["flat"].choose(feat, margins["flat"])]
    corrected = gen.amend(z, last, off, idx, code)
    flat = core(x, corrected, evidence="raw")[0][:, :, 0]
    point, inputs = core.features(x, z - off)
    q = core.quantiles(inputs)
    width = (q[:, :, 2] - q[:, :, 0]).clamp_min(1e-6)
    reference = point + core.updates(q)[1]
    hist = x[:, :, 0]
    period = gen.period
    recent = hist[:, -period:]
    h = torch.stack(
        [
            hist.std(1, unbiased=False),
            hist.diff(dim=1).std(1, unbiased=False),
            recent.std(1, unbiased=False),
            recent.diff(dim=1).std(1, unbiased=False),
            hist[:, -1] - hist[:, -2],
            (hist[:, -1] - hist[:, -4]) / 3,
            (hist[:, -1] - hist[:, -7]) / 6,
            hist[:, -1] - recent.mean(1),
        ],
        1,
    )
    return dict(
        raw=raw,
        flat=flat,
        reference=reference,
        width=width,
        candidate=mask.any(2),
        history=h,
        tail=hist[:, -7:],
    )


@torch.inference_mode()
def run(pair, seed, device, dest, split):
    bundle = load(pair, seed, device)
    meta = dict(dataset=pair[0][0], seed=seed, device=str(device), split=split)
    for job, scope in zip(pair, ("short", "long")):
        d = load_reproduction(job)
        h, n = job[1:3]
        lo, hi = (d.train_end, d.test_start) if split == "val" else (d.test_start, len(d.values))
        ids = d.origins(lo, hi)
        assert ids[0] >= lo and ids[-1] + n <= hi
        cutoff, turn = target_turns(d.values, d.train_end)
        batch = data_batches(d.values, h, n, device)
        cache = {}
        for i in range(0, len(ids), 128):
            x, z, y = batch.tensors(ids[i : i + 128])
            out = states(bundle, x, z)
            if i == 0:
                alt = z.clone()
                alt[:, n // 2 :] += 3
                revised = states(bundle, x, alt)
                maxdiff = max(
                    float((out[k][:, : n // 2] - revised[k][:, : n // 2]).abs().max())
                    for k in ("raw", "reference", "width", "flat")
                )
                assert maxdiff < 5e-5
            for k, v in dict(**out, y=y).items():
                cache.setdefault(k, []).append(v.cpu().numpy())
        data = {k: np.concatenate(parts) for k, parts in cache.items()}
        truth = turn[ids[:, None] + np.arange(n)]
        # Last label is excluded from every scoring region.
        truth[:, -1] = 0
        np.savez(
            dest / (scope + ".npz"), **data, turn=truth, origin=ids, threshold=cutoff, lo=lo, hi=hi
        )
        meta[scope] = dict(windows=len(ids), cutoff=float(cutoff), prefix=maxdiff)
    save_report(dest, meta)

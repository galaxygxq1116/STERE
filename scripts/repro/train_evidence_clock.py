from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train_turn_motion import read, partition, tensorize, targets, EPOCHS, emit, save_report
from cache_turn_information import load, load_reproduction, data_batches
from ts_benchmark.baselines.trajectory.evidence_clock import MODES, EvidenceClock, inputs

ROOT = Path("artifacts/dag_evidence_clock/official_w_future_v1")


@torch.no_grad()
def prepare(d, batch, gen, ix, device):
    result = []
    for start in range(0, len(ix), 128):
        ids = ix[start : start + 128]
        x, z, y = batch.tensors(d["origin"][ids])
        torch.testing.assert_close(y, torch.as_tensor(d["y"][ids], device=device))
        st = tensorize(d, ids, device)
        values = inputs(st, x, z, gen)
        labels, _ = targets(
            y, st["tail"], torch.as_tensor(d["turn"][ids], device=device), values[2]
        )
        result.append((*values, y, labels))
    return tuple(torch.cat(v) for v in zip(*result))


def loss(net, batch):
    pred, issued = net.rollout(*batch[:8])
    y, labels = batch[8:]
    logits, sign = [v[:, :-3] for v in issued[:2]]
    event = (labels != 0).float()
    error = (pred - y).abs().mean()
    error = error + 0.1 * F.binary_cross_entropy_with_logits(logits, event)
    return error + 0.03 * (
        F.binary_cross_entropy_with_logits(sign, (labels > 0).float(), reduction="none") * event
    ).sum() / event.sum().clamp_min(1.0)


def fit(groups, mode, channels, seed, device):
    torch.manual_seed(seed)
    net = EvidenceClock(channels, mode).to(device)
    x = torch.cat([tr[1].flatten(0, 1) for tr, _ in groups])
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
    best = float("inf")
    log = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for _ in range(7):
            opt.zero_grad(set_to_none=True)
            for tr, _ in groups:
                ix = torch.as_tensor(rng.integers(len(tr[0]), size=96), device=device)
                (0.5 * loss(net, [v[ix] for v in tr])).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            mae = [float((net.rollout(*va[:8])[0] - va[8]).abs().mean()) for _, va in groups]
        log.append(mae)
        if np.mean(mae) < best:
            best = np.mean(mae)
            chosen = epoch
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    assert np.isfinite(log).all()
    return weights, dict(epoch=chosen, log=log, parameters=sum(p.numel() for p in net.parameters()))


def train(pair, seed, device, dest, modes=MODES):
    gen = load(pair, seed, device)[1]
    groups = []
    for j, s in zip(pair, ("short", "long")):
        d = read("policy", j[0], seed, s)
        data = load_reproduction(j)
        batch = data_batches(data.values, *j[1:3], device)
        groups.append([prepare(d, batch, gen, ix, device) for ix in partition(d)])
    channels = len(data.exog_columns)
    weights, settings = {}, {}
    for mode in modes:
        weights[mode], settings[mode] = fit(groups, mode, channels, seed, device)
    emit(dest / "clock.pt", dict(weights=weights, channels=channels))
    save_report(dest, dict(dataset=pair[0][0], seed=seed, device=str(device), settings=settings))

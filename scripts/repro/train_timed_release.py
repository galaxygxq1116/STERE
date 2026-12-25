import json
from pathlib import Path
import numpy as np
import torch
from train_conditional_utility import (
    OUT as PRIOR,
    fold,
    emit,
    save_report,
    step_period,
    load_base,
    cases,
    join,
    fit,
)
from ts_benchmark.baselines.trajectory.timed_release import Memory, ReleaseValue, BANK

OUT = Path("artifacts/dag_timed_release/official_w_future_v1")


def paths(gen, z, last, offset, idx):
    yield z
    for a in range(1, 7):
        yield gen.amend(z, last, offset, idx, torch.full_like(idx[:, 0], a))


def bank_data(data, arm):
    x, s, c, values, synth = data
    return x, s, c, values[:, list(BANK[arm])], synth


@torch.no_grad()
def local(nets, params, data, key):
    x, s, c, values, synth = data
    all_cost = values[:, :7]
    observed = values[:, 7].bool()
    chosen = {
        k: c.new_tensor(BANK[k])[net.choose((x, s, c), params[k]["margin"])]
        for k, net in nets.items()
    }
    chosen["timed_flat"] = torch.where(chosen["timed"] > 2, chosen["timed"] + 2, chosen["timed"])
    chosen["keep"] = torch.zeros_like(c)
    chosen["best_static"] = all_cost[:, [0, 1, 2, 5, 6]].min(1).indices
    chosen["best_static"] = c.new_tensor(BANK["flat"])[chosen["best_static"]]
    chosen["best_timed"] = all_cost[:, :5].argmin(1)
    delay = chosen["timed"] >= 3
    rows = []
    for name, mask in [
        ("natural", ~synth),
        ("artificial", synth),
        ("complete", ~synth & observed),
        ("delayed_complete", ~synth & observed & delay),
        ("delayed_cut", ~synth & ~observed & delay),
    ]:
        if not mask.any():
            continue
        for arm, code in chosen.items():
            delta = all_cost.gather(1, code[:, None])[:, 0][mask]
            rows.append(
                dict(
                    **key,
                    kind=name,
                    arm=arm,
                    n=int(mask.sum()),
                    mae=float(delta.mean()),
                    count_delay=int(((code >= 3) & (code <= 4) & mask).sum()),
                )
            )
    return rows


def train(pair, seed, device, dest):
    name = pair[0][0]
    suffix = f"seed_{seed}/" + name
    teacher, v, end, start = fold(pair, seed, device)
    teacher.load_state_dict(
        torch.load(
            PRIOR / "teacher" / suffix / "teacher.pt", map_location="cpu", weights_only=True
        )["weights"]
    )
    teacher.eval()
    cand = Memory(v[:end, 1:], step_period(name)).to(device)
    core, _, d = load_base(pair, seed, device)
    changes = Memory(d.values[: d.train_end, 1:], step_period(name)).to(device)
    previous = json.loads((PRIOR / "utility" / suffix / "complete.json").read_text())

    def draw(net, gen, values, lo, hi, size, offset):
        torch.manual_seed(seed + offset)
        rng = np.random.default_rng(seed + offset)
        return [
            cases(net, gen, values, j, lo, hi, size, device, rng, alternatives=paths) for j in pair
        ]

    tr = draw(teacher, cand, v, start, len(v), 1024, 10)
    va = draw(core, changes, d.values, d.train_end, d.test_start, 384, 20)
    counts = {
        k: [[int((~p[4]).sum()), int(p[4].sum())] for p in group]
        for k, group in [("train", tr), ("val", va)]
    }
    assert counts == previous["counts"]
    trainset, valset = join(tr), join(va)
    nets, params = {}, {}
    for k in BANK:
        torch.manual_seed(seed)
        nets[k] = ReleaseValue(len(d.exog_columns), k != "exo_timed").to(device)
        params[k] = fit(nets[k], bank_data(trainset, k), bank_data(valset, k), seed)
    assert len({v["parameters"] for v in params.values()}) == 1
    emit(
        dest / "release.pt",
        dict(
            settings=params,
            weights={k: {i: v.cpu() for i, v in m.state_dict().items()} for k, m in nets.items()},
        ),
    )
    rows = []
    for split, group in [
        ("val", va),
        ("test", draw(core, changes, d.values, d.test_start, len(d.values), 768, 30)),
    ]:
        for scope, part in zip(("short", "long"), group):
            rows.extend(
                local(nets, params, part, dict(split=split, dataset=name, scope=scope, seed=seed))
            )
    save_report(
        dest,
        dict(
            dataset=name, seed=seed, device=str(device), counts=counts, settings=params, local=rows
        ),
    )

import json
from eval_turn_generation import (
    torch,
    np,
    ROOT,
    save_report,
    restore as load,
    decision_inputs,
    read,
    tensorize,
    load_reproduction,
    data_batches,
    metrics,
    target_turns,
)
from train_turn_generation import split, prepare
from ts_benchmark.baselines.trajectory.turn_generation import activation

SETTINGS = {
    "calibrated": ("generate", "dual", False),
    "cal_plain": ("generate", None, False),
    "local_dual": ("generate", "dual", True),
    "local_path": ("generate", "path_cost", True),
    "local_plain": ("generate", None, True),
    "local_instant": ("instant", None, True),
    "local_forecast": ("forecast", None, True),
    "local_no_ext": ("no_ext", None, True),
}
GRID = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0)


def changes(nets, f):
    out = {}
    for name, net in nets.items():
        if name in ("dual", "path_cost"):
            continue
        issued = net.issue(f)
        a = decision_inputs(f, issued, net.cut)
        for k, (model, rule, local) in SETTINGS.items():
            if name == model:
                out[k] = net, issued, a, nets.get(rule), local
    return out


@torch.inference_mode()
def tune(pair, seed, device, dest):
    core, clock, head, tilt, _, nets, _, expected = load(pair, seed, device)
    logs = {k: [] for k in SETTINGS}
    for j, s in zip(pair, ("short", "long")):
        d = read("policy", j[0], seed, s)
        src = load_reproduction(j)
        assert int(d["hi"]) <= src.test_start
        batch = data_batches(src.values, *j[1:3], device)
        ids = split(d)[2]
        b, f, y = prepare((core, clock, head, tilt), d, batch, ids, device, float(d["threshold"]))[
            :3
        ]
        for k, (m, issue, a, rule, local) in changes(nets, f).items():
            logs[k].append(
                [
                    float((b + activation(m, issue, a, rule, t, local) - y).abs().mean())
                    for t in GRID
                ]
            )
    biases = {k: GRID[np.mean(v, axis=0).argmin()] for k, v in logs.items()}
    assert biases["calibrated"] == expected
    save_report(
        dest, dict(dataset=pair[0][0], seed=seed, device=str(device), bias=biases, scores=logs)
    )


def restore(pair, seed, device):
    path = ROOT / "tune" / f"seed_{seed}" / pair[0][0] / "complete.json"
    return (*load(pair, seed, device), json.loads(path.read_text())["bias"])

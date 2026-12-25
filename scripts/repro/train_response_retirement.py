import json
from train_local_evolution import (
    ROOT as PRIOR,
    Path,
    torch,
    np,
    load,
    read,
    split,
    emit,
    load_reproduction,
    data_batches,
    clock_for,
    save_report,
    LocalResponse,
)
from train_evidence_clock import tensorize
from ts_benchmark.baselines.trajectory.response_retirement import F


def upstream(pair, seed, device):
    name = pair[0][0]
    rel = Path(f"seed_{seed}") / name
    ckpt = torch.load(
        PRIOR / "policy" / rel / "evolution.pt", map_location="cpu", weights_only=True
    )
    tilt = json.loads((PRIOR / "controls" / rel / "complete.json").read_text())["constants"]["tilt"]
    net = LocalResponse(ckpt["channels"], "both_local")
    net.load_state_dict(ckpt["weights"]["both_local"])
    return (
        load(pair, seed, device),
        clock_for(name, seed, device),
        net.eval().to(device),
        torch.tensor(tilt, device=device),
    )

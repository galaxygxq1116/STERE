from eval_turn_revision import (
    upstream,
    torch,
    np,
    read,
    tensorize,
    save_report,
    load_reproduction,
    data_batches,
    metrics,
    target_turns,
    FixedTimeDecoder,
)
from train_turn_generation import ROOT, TurnGenerator, decision_inputs
from ts_benchmark.baselines.trajectory.bidirectional_value import Decision


def restore(pair, seed, device):
    core, clock, head, tilt = upstream(pair, seed, device)
    path = ROOT / "policy" / f"seed_{seed}" / pair[0][0] / "generator.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    nets = {}
    for k, v in ckpt["models"].items():
        m = TurnGenerator(len(v["mean"]), k)
        m.load_state_dict(v)
        nets[k] = m.eval().to(device)
    for k, v in ckpt["rules"].items():
        m = Decision(k)
        m.load_state_dict(v)
        nets[k] = m.eval().to(device)
    return (
        core,
        clock,
        head,
        tilt,
        FixedTimeDecoder(clock, head, tilt).eval(),
        nets,
        ckpt["rate"],
        ckpt["bias"],
    )

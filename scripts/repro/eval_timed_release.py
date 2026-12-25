import torch
from eval_conditional_utility import target_turns, turn_metrics, load_reproduction, data_batches
from train_timed_release import OUT, BANK, Memory, ReleaseValue, load_base, step_period


def load(pair, seed, device):
    core, _, d = load_base(pair, seed, device)
    gen = Memory(d.values[: d.train_end, 1:], step_period(pair[0][0])).to(device)
    state = torch.load(
        OUT / "policy" / f"seed_{seed}" / pair[0][0] / "release.pt",
        map_location="cpu",
        weights_only=True,
    )
    nets = {}
    for arm in BANK:
        net = ReleaseValue(len(d.exog_columns), arm != "exo_timed")
        net.load_state_dict(state["weights"][arm])
        nets[arm] = net.eval().to(device)
    return core, gen, nets, {k: v["margin"] for k, v in state["settings"].items()}

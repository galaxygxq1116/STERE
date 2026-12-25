from level_turn_generation import torch, load_reproduction, data_batches, metrics, target_turns
from train_separated_motion import ROOT, upstream, Evolution


def restore(pair, seed, device):
    path = ROOT / "policy" / f"seed_{seed}" / pair[0][0] / "evolution.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    models = {}
    for k, weights in ckpt["weights"].items():
        net = Evolution(k)
        net.load_state_dict(weights)
        models[k] = net.eval().to(device)
    return upstream(pair, seed, device), models

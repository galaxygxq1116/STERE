import torch
from train_turn_dynamics import emit, save_report, read, partition, EPOCHS

INPUTS = ("history", "flat", "tail", "reference", "raw", "candidate", "width")


def tensorize(data, ix, device):
    return {k: torch.as_tensor(data[k][ix], device=device) for k in INPUTS}


def targets(y, tail, turn, unit):
    # The final step lacks the next sample. Exclude it and every incomplete triple.
    step = y.diff(dim=1, prepend=tail[:, -1:])
    size = torch.minimum(step[:, 1:].abs(), step[:, :-1].abs()) / unit
    return turn[:, :-1].unfold(1, 3, 1).float(), size.unfold(1, 3, 1).clamp_max(6.0)

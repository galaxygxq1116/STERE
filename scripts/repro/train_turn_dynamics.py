import numpy as np
from train_response_transfer import emit, save_report
from probe_turn_information import read

EPOCHS = 15


def sample(x, n):
    return x[np.linspace(0, len(x) - 1, min(n, len(x)), dtype=int)]


def partition(data):
    ids = data["origin"]
    h = data["flat"].shape[1]
    cut = int(data["lo"] + 0.6 * (data["hi"] - data["lo"]))
    early = np.where(ids + h <= cut)[0]
    late = np.where(ids >= cut)[0]
    assert len(early) > 0 and len(late) > 0 and ids[early[-1]] + h <= ids[late[0]]
    return sample(early, 1024), sample(late, 512)

import numpy as np


def turn_type(difference):
    before, after = difference[:, :-1], difference[:, 1:]
    return np.where((before > 0) & (after < 0), 1, np.where((before < 0) & (after > 0), -1, 0))

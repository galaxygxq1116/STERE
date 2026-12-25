import numpy as np


def sample_origins(origins, maximum):
    if len(origins) <= maximum:
        return origins
    return origins[np.linspace(0, len(origins) - 1, maximum, dtype=int)]

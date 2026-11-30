import numpy as np


def crps(X, y):
    """Fair ensemble CRPS per cell. X (n, m) members (sorted here), y (n,)."""
    X = np.sort(np.asarray(X, float), 1); m = X.shape[1]; i = np.arange(1, m + 1)
    return np.abs(X - y[:, None]).mean(1) - (X * (2 * i - m - 1)).sum(1) / (m * (m - 1))

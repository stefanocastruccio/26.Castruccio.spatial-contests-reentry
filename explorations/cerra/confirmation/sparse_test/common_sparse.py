"""Sparse-network test (DESIGN.md): data, days and split imported unchanged from ../archive_test/common.py; new masks."""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["OUT_DIR"] = os.environ.get("SPARSE_OUT", os.path.join(HERE, "out"))
sys.path.insert(0, os.path.join(HERE, "..", "archive_test"))
from common import load, split_ids, OUT  # noqa: E402,F401

TASKS = {"sparse2": 0.02, "sparse05": 0.005}


def masks(D, day_idx, task):
    """Boolean (74, 117) mask of WITHHELD land cells: every land cell except a random sparse network."""
    land = D["land"]; cells = np.flatnonzero(land)
    rng = np.random.default_rng(1000 * int(day_idx) + (3 if task == "sparse2" else 4))
    obs = rng.choice(cells, int(round(TASKS[task] * len(cells))), replace=False)
    m = land.copy(); m.flat[obs] = False
    return m


def save_obj(path, arrays):
    """Save a list of 1-d arrays (possibly of different lengths) as an object array."""
    a = np.empty(len(arrays), dtype=object)
    for i, x in enumerate(arrays): a[i] = np.asarray(x, float)
    np.save(path, a, allow_pickle=True)

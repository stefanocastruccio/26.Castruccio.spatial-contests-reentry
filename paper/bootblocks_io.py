"""Spatial blocks of the test locations for the block bootstrap (make_bootstrap.py, make_bootblocks_all.py,
make_diagnostics.py, make_gapdist_fig.py, make_kaust_b_bootstrap.py). k-means on the test coordinates can give slightly different partitions with different library
versions or hardware, so the partitions used in the paper are stored in paper/tables/blocks/<key>_k<K>.npz (test row
indices and block labels) and read back; they are computed (k-means, n_init=3, random_state=0) and written only when the
file is missing."""
import os
import numpy as np
from sklearn.cluster import KMeans

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "blocks")


def blocks(ds, idx, xy, K, n_init=3, tag=""):
    """Block label of each test location; idx are the dataset row indices of the test locations, in the order of xy."""
    f = os.path.join(DIR, f"{ds}{tag}_k{K}.npz"); idx = np.asarray(idx)
    if os.path.exists(f):
        z = np.load(f)
        if not np.array_equal(z["idx"], idx):
            raise ValueError(f"{f}: stored test indices differ from the ones given")
        return z["labels"].astype(int)
    lab = KMeans(K, n_init=n_init, random_state=0).fit_predict(xy)
    os.makedirs(DIR, exist_ok=True); np.savez_compressed(f, idx=idx, labels=lab.astype(np.int16))
    return lab

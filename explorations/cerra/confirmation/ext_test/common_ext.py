"""Extended test (DESIGN.md): the code and choices of ../full_test with the test days = all wet days of 2019."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["SCALE_OUT"] = os.environ.get("EXT_OUT", os.path.join(HERE, "out")); os.environ["TEST_DAYS"] = "wet2021_2025"
FULL = os.path.join(HERE, "..", "full_test"); FULL_OUT = os.path.join(FULL, "out")
SPARSE = os.path.join(HERE, "..", "sparse_test"); SPARSE_OUT0 = os.path.join(SPARSE, "out")
sys.path.insert(0, FULL); sys.path.insert(1, SPARSE)
from common_scale import load, split_ids, masks, OUT, TASKS, save_obj, alpine_archive, source  # noqa: E402,F401
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402
Q = (np.arange(1, 33) - 0.5) / 32; ZQ = norm.ppf(Q)


def setup():
    D = load(); tr, va, vd, td = split_ids(D); assert len(td) == 983, len(td)   # stage S count (2026-11-29), was the pilot's 196
    if os.environ.get("NDAYS"): td = td[:int(os.environ["NDAYS"])]   # smoke test only
    return D, tr, vd, td, np.flatnonzero(D["land"].ravel())

"""Method 5: TabICL (coordinates and elevation as features; the day's observed cells as context, random subset of at most
CTX cells). Test days only (no choices to make)."""
import os, sys, time, numpy as np
from tabicl import TabICLRegressor
from common import load, split_ids, masks, OUT

CTX = int(os.environ.get("CTX", "4000"))
D = load(); tr, va, vd, td = split_ids(D); land = D["land"]; cells = np.flatnonzero(land.ravel())
F = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells], D["z"].ravel()[cells]]
task = sys.argv[1]; rs = np.random.default_rng(5); preds = []; t0 = time.time()
for d in td:
    m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); y = D["tp"][d].ravel()[cells]
    if len(o) > CTX: o = rs.choice(o, CTX, replace=False)
    reg = TabICLRegressor(device="cpu", random_state=0).fit(F[o], y[o])
    preds.append(np.maximum(reg.predict(F[m]), 0)); print(d, f"{time.time() - t0:.0f}s", flush=True)
np.save(f"{OUT}/pred_tabicl_{task}.npy", np.array(preds, dtype=object), allow_pickle=True)
print("done", flush=True)

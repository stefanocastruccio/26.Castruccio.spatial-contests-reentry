"""Method 5: TabICL (coordinates and elevation as features; the day's observed cells as context). usage: tabicl_run.py TASK"""
import os, sys, time, numpy as np
from tabicl import TabICLRegressor
from common_sparse import load, split_ids, masks, OUT, save_obj

CTX = int(os.environ.get("CTX", "4000"))
D = load(); tr, va, vd, td = split_ids(D); land = D["land"]; cells = np.flatnonzero(land.ravel())
F = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells], D["z"].ravel()[cells]]
task = sys.argv[1]; rs = np.random.default_rng(5); preds = []; t0 = time.time()
days = td[:int(sys.argv[2])] if len(sys.argv) > 2 else td  # second argument: smoke test only
for d in days:
    m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); y = D["tp"][d].ravel()[cells]
    if len(o) > CTX: o = rs.choice(o, CTX, replace=False)
    reg = TabICLRegressor(device="cpu", random_state=0).fit(F[o], y[o])
    preds.append(np.maximum(reg.predict(F[m]), 0)); print(d, f"{time.time() - t0:.0f}s", flush=True)
save_obj(f"{OUT}/pred_tabicl_{task}.npy", preds)
print("done", flush=True)

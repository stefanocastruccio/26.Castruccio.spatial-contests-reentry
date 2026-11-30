"""Part S, methods S3/S4 (../sparse_test/tabicl_arch.py methods 6/7) with archive `name`. usage: tabicl_arch.py ARCH TASK"""
import json, sys, time, numpy as np
from tabicl import TabICLRegressor
from common_scale import load, split_ids, masks, OUT, save_obj, alpine_archive
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "sparse_test"))
from archive_feats import Archive

name, task = sys.argv[1], sys.argv[2]
D = load(); tr, va, vd, td = split_ids(D); land = D["land"]; cells = np.flatnonzero(land.ravel())
AR = alpine_archive(D, tr, name); A = Archive(dict(tp=AR, land=land), np.arange(len(AR)))
shrink = json.load(open(f"{OUT}/archive_choices_{name}.json"))[task]["sk_shrink"]
F = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells], D["z"].ravel()[cells], A.mu, A.sd, A.L[:, :10]]
days = td[:int(sys.argv[3])] if len(sys.argv) > 3 else td
P6, P7 = [], []; t0 = time.time()
for d in days:
    m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m); y = D["tp"][d].ravel()[cells]
    P6.append(np.maximum(TabICLRegressor(device="cpu", random_state=0).fit(F[o], y[o]).predict(F[mi]), 0))
    pm, loo = A.sk(y[o], o, mi, shrink)
    P7.append(np.maximum(TabICLRegressor(device="cpu", random_state=0).fit(np.c_[F[o], loo], y[o]).predict(np.c_[F[mi], pm]), 0))
    print(d, f"{time.time() - t0:.0f}s", flush=True)
save_obj(f"{OUT}/pred_tabicl_arch_{name}_{task}.npy", P6); save_obj(f"{OUT}/pred_tabicl_archsk_{name}_{task}.npy", P7)
print("done", flush=True)

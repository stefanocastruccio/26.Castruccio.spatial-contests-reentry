"""Addendum A methods 6 (tabicl_arch: archive features) and 7 (tabicl_archsk: + archive simple kriging, leave-one-out at
the context cells). usage: tabicl_arch.py TASK [n_days: smoke test only]"""
import json, os, sys, time, numpy as np
from tabicl import TabICLRegressor
from common_sparse import load, split_ids, masks, OUT, save_obj
from archive_feats import Archive

D = load(); tr, va, vd, td = split_ids(D); land = D["land"]; cells = np.flatnonzero(land.ravel())
A = Archive(D, tr); task = sys.argv[1]; shrink = json.load(open(f"{OUT}/archive_choices.json"))[task]["sk_shrink"]
F = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells], D["z"].ravel()[cells], A.mu, A.sd, A.L[:, :10]]
days = td[:int(sys.argv[2])] if len(sys.argv) > 2 else td
P6, P7 = [], []; t0 = time.time()
for d in days:
    m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m); y = D["tp"][d].ravel()[cells]
    P6.append(np.maximum(TabICLRegressor(device="cpu", random_state=0).fit(F[o], y[o]).predict(F[mi]), 0))
    pm, loo = A.sk(y[o], o, mi, shrink)
    P7.append(np.maximum(TabICLRegressor(device="cpu", random_state=0).fit(np.c_[F[o], loo], y[o]).predict(np.c_[F[mi], pm]), 0))
    print(d, f"{time.time() - t0:.0f}s", flush=True)
save_obj(f"{OUT}/pred_tabicl_arch_{task}.npy", P6); save_obj(f"{OUT}/pred_tabicl_archsk_{task}.npy", P7)
print("done", flush=True)

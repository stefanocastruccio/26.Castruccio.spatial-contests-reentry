"""TabICL on the 196 test days (../full_test/tabicl_arch.py and members_scale.py; ../sparse_test/tabicl_run.py for `day`):
one fit per day, point = TabICL mean, members = its quantiles at (i - 0.5)/32. usage: tabicl_ext.py day|arch|archsk ARCH TASK"""
import json, sys, time, numpy as np
from tabicl import TabICLRegressor
from common_ext import setup, masks, OUT, save_obj, alpine_archive, FULL_OUT, Q
from archive_feats import Archive

variant, name, task = sys.argv[1:4]; D, tr, vd, td, cells = setup(); land = D["land"]; t0 = time.time()
F = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells], D["z"].ravel()[cells]]
if variant != "day":
    AR = alpine_archive(D, tr, name); A = Archive(dict(tp=AR, land=land), np.arange(len(AR))); del AR
    F = np.c_[F, A.mu, A.sd, A.L[:, :10]]; shrink = json.load(open(f"{FULL_OUT}/archive_choices_{name}.json"))[task]["sk_shrink"]
P, M = [], []
for d in td:
    m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m); y = D["tp"][d].ravel()[cells]
    Fo, Fm = F[o], F[mi]
    if variant == "archsk": pm, loo = A.sk(y[o], o, mi, shrink); Fo, Fm = np.c_[Fo, loo], np.c_[Fm, pm]
    out = TabICLRegressor(device="cpu", random_state=0).fit(Fo, y[o]).predict(Fm, output_type=["mean", "quantiles"], alphas=list(Q))
    P.append(np.maximum(np.asarray(out["mean"]).ravel(), 0))
    M.append(np.sort(np.maximum(np.asarray(out["quantiles"]).reshape(len(mi), -1), 0), 1)); print(d, f"{time.time() - t0:.0f}s", flush=True)
tag = "tabicl" if variant == "day" else f"tabicl_{variant}_{name}"
save_obj(f"{OUT}/pred_{tag}_{task}.npy", P); save_obj(f"{OUT}/members_{tag}_{task}.npy", M); print("done", flush=True)

"""Day-only regression kriging (../sparse_test/rk.py and members.py rk, unchanged formulas) or Z2 borrowed-covariance RK
(../full_test/rk_borrowed.py, members_scale.py rkb) on the 196 test days; point = kriging mean (clipped), members = Gaussian
quantiles (clipped). Fitting subset drawn with seed = day index; days in parallel (NJ).
usage: rk_ext.py day TASK | rk_ext.py REGION TASK"""
import json, os, sys, time, numpy as np
from scipy.spatial import cKDTree
from joblib import Parallel, delayed
from common_ext import setup, masks, OUT, save_obj, FULL_OUT, ZQ, SPARSE
import scipy.linalg as sl
from scipy.optimize import minimize
from scipy.special import kv, gamma
kind, task = sys.argv[1], sys.argv[2]
src = open(os.path.join(SPARSE, "rk.py")).read()
exec(src[src.index("def matern"):src.index("def predict")])          # matern() and fit() of ../sparse_test/rk.py
D, tr, vd, td, cells = setup(); t0 = time.time()
XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]; Zc = D["z"].ravel()[cells] / 1000.0
if kind != "day":
    pr = json.load(open(f"{FULL_OUT}/rk_borrowed_{kind}_fit.json"))["median"]; PAR = (pr["range_km"], pr["nu"], pr["nugget_frac"])


def one(d):
    rs = np.random.default_rng(int(d)); m = masks(D, d, task).ravel()[cells]; o = ~m; y = D["tp"][d].ravel()[cells]
    A_ = np.c_[np.ones(o.sum()), Zc[o]]; beta = np.linalg.lstsq(A_, y[o], rcond=None)[0]; r = y[o] - A_ @ beta
    sub = rs.choice(o.sum(), min(2000, o.sum()), replace=False)
    rg, nu, g = fit(XY[o][sub], r[sub]) if kind == "day" else PAR
    xs = XY[o][sub]; H = np.sqrt(((xs[:, None] - xs[None]) ** 2).sum(-1))
    Ks = (1 - g) * matern(H, rg, nu) + g * np.eye(len(sub)); s2 = float(r[sub] @ np.linalg.solve(Ks + 1e-8 * np.eye(len(sub)), r[sub]) / len(sub))
    k = min(150, int(o.sum())); _, J = cKDTree(XY[o]).query(XY[m], k=k); J = J.reshape(len(J), k)
    Xm = XY[m]; mu = np.empty(m.sum()); var = np.empty(m.sum())
    for s in range(0, len(J), 1000):
        Jc = J[s:s + 1000]; P = XY[o][Jc]; n = len(Jc)
        Hs = np.sqrt(((P[:, :, None] - P[:, None]) ** 2).sum(-1)); h0 = np.sqrt(((Xm[s:s + n][:, None] - P) ** 2).sum(-1))
        K = (1 - g) * matern(Hs, rg, nu) + g * np.eye(k); k0 = (1 - g) * matern(h0, rg, nu)
        Ka = np.zeros((n, k + 1, k + 1)); Ka[:, :k, :k] = K; Ka[:, :k, k] = 1; Ka[:, k, :k] = 1
        b = np.c_[k0, np.ones(n)]; sol = np.linalg.solve(Ka, b[:, :, None])[:, :, 0]; w, lam = sol[:, :k], sol[:, k]
        mu[s:s + n] = np.c_[np.ones(n), Zc[m][s:s + n]] @ beta + (w * r[Jc]).sum(1)
        var[s:s + n] = np.maximum(s2 * (1 - (w * k0).sum(1) - lam), 0)
    return np.maximum(mu, 0), np.maximum(mu[:, None] + np.sqrt(var)[:, None] * ZQ[None], 0)


res = Parallel(n_jobs=int(os.environ.get("NJ", "1")), backend="multiprocessing")(delayed(one)(d) for d in td)
tag = "rk" if kind == "day" else f"rkb_{kind}"
save_obj(f"{OUT}/pred_{tag}_{task}.npy", [p for p, _ in res]); save_obj(f"{OUT}/members_{tag}_{task}.npy", [mm for _, mm in res])
print("done", f"{time.time() - t0:.0f}s", flush=True)

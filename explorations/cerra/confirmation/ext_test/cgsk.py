"""DESIGN.md section 2: censored-Gaussian (anamorphosis) archive simple kriging. Shrinkage chosen on the 2018 validation
days by CRPS; then point predictions and 32 members on the 196 test days. usage: cgsk.py ARCH"""
import json, sys, time, numpy as np, scipy.linalg as sl
from scipy.stats import norm, gamma as gam
from scipy.special import roots_hermitenorm
import os
from joblib import Parallel, delayed
from common_ext import setup, masks, OUT, TASKS, save_obj, alpine_archive
from probscore_lib import crps

THR, NB, NS, TH = 0.1, 100, 32, 5
NJ = int(os.environ.get("NJ", "8")); SMOKE = os.environ.get("SMOKE")  # SMOKE: 2 days, 1 shrinkage, no files
name = sys.argv[1]; t0 = time.time(); D, tr, vd, td, cells = setup(); land = D["land"]
X = D["tp"][:, land].astype(np.float64); AR = alpine_archive(D, tr, name)[:, land].astype(np.float64); n = len(AR)

# marginals: dry probability and truncated gamma of wet amounts (Thom approximation of the ML shape)
wet = AR >= THR; p0 = np.clip(1 - wet.mean(0), 1 / (n + 1), n / (n + 1))
nw = np.maximum(wet.sum(0), 1); mw = np.where(wet, AR, 0).sum(0) / nw
ml = np.where(wet, np.log(np.maximum(AR, THR)), 0).sum(0) / nw; A_ = np.maximum(np.log(mw) - ml, 1e-6)
shape = (1 + np.sqrt(1 + 4 * A_ / 3)) / (4 * A_); scale = mw / shape; G0 = gam.cdf(THR, shape, scale=scale)
c = norm.ppf(p0); print(name, "archive days", n, "min wet days per cell", int(wet.sum(0).min()), flush=True)


def to_z(y, j):
    u = p0[j] + (1 - p0[j]) * (gam.cdf(np.maximum(y, THR), shape[j], scale=scale[j]) - G0[j]) / (1 - G0[j])
    return norm.ppf(np.clip(u, 1e-9, 1 - 1e-9))


def to_y(z, j):
    u = norm.cdf(z); v = np.clip((u - p0[j]) / (1 - p0[j]), 0, 1 - 1e-12)
    y = gam.ppf(G0[j] + v * (1 - G0[j]), shape[j], scale=scale[j]); return np.where(u <= p0[j], 0.0, y)


J = np.arange(AR.shape[1]); Zs = np.where(wet, to_z(AR, J), -norm.pdf(c) / norm.cdf(c))
Zs = (Zs - Zs.mean(0)) / Zs.std(0); R = Zs.T @ Zs / n; del Zs, AR
print("correlation done", f"{time.time() - t0:.0f}s", flush=True)
xh, wh = roots_hermitenorm(20); wh = wh / wh.sum()


def predict(d, task, a):
    rs = np.random.default_rng(int(d)); m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m)
    y = X[d, o]; dry = y < THR; zo = np.where(dry, -norm.pdf(c[o]) / norm.cdf(c[o]), to_z(y, o))
    Soo = (1 - a) * R[np.ix_(o, o)]; Soo[np.diag_indices(len(o))] = 1.0; Soo += 1e-6 * np.eye(len(o))
    Smo = (1 - a) * R[np.ix_(mi, o)]; G = sl.solve(Soo, Smo.T, assume_a="pos").T; v = np.maximum(1 - (G * Smo).sum(1), 1e-9)
    draws = []
    if dry.any():
        Qp = np.linalg.inv(Soo); cen = np.flatnonzero(dry)
        for it in range(NB + NS * TH):
            for i in cen:
                mu_i = zo[i] - (Qp[i] @ zo) / Qp[i, i]; s_i = 1 / np.sqrt(Qp[i, i])
                ub = norm.cdf((c[o][i] - mu_i) / s_i); zo[i] = mu_i + s_i * norm.ppf(np.clip(rs.uniform() * ub, 1e-300, 1 - 1e-16))
            if it >= NB and (it - NB) % TH == TH - 1: draws.append(zo.copy())
    else: draws = [zo] * NS
    MU = np.stack([G @ z for z in draws])                               # (NS, n_withheld)
    pt = np.mean([sum(w * to_y(mk + np.sqrt(v) * x, mi) for x, w in zip(xh, wh)) for mk in MU], 0)
    mem = np.sort(to_y(MU + np.sqrt(v)[None] * rs.standard_normal(MU.shape), mi).T, 1)
    return pt, mem, X[d, mi]


ch = {}
for task in TASKS:
    val = {}
    if SMOKE: vd, td = vd[:2], td[:2]
    for a in ((0.1,) if SMOKE else (0.01, 0.03, 0.1, 0.3, 0.6)):
        res = Parallel(n_jobs=NJ, backend="multiprocessing")(delayed(predict)(d, task, a) for d in vd)
        val[a] = dict(crps=float(np.concatenate([crps(mm, yy) for _, mm, yy in res]).mean()),
                      rmse=float(np.sqrt(np.mean(np.concatenate([(p - yy) ** 2 for p, _, yy in res])))))
        print(task, a, val[a], f"{time.time() - t0:.0f}s", flush=True)
    a = min(val, key=lambda k: val[k]["crps"]); ch[task] = dict(shrink=a, val_crps=val[a]["crps"], val_rmse=val[a]["rmse"],
                                                             grid={str(k): v for k, v in val.items()})
    if SMOKE: break
    json.dump(ch, open(f"{OUT}/cgsk_choices_{name}.json", "w"), indent=1)
    res = Parallel(n_jobs=NJ, backend="multiprocessing")(delayed(predict)(d, task, a) for d in td)
    save_obj(f"{OUT}/pred_cgsk_{name}_{task}.npy", [p for p, _, _ in res]); save_obj(f"{OUT}/members_cgsk_{name}_{task}.npy", [mm for _, mm, _ in res])
    print(task, "test done", f"{time.time() - t0:.0f}s", flush=True)
print("done", flush=True)

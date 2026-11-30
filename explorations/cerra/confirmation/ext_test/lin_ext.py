"""Archive SK (point and members), EOF (point) and log-scale SK (members) on the 196 test days with the choices stored in
../full_test/out (code of ../full_test/arch_lin.py and members_scale.py). Also writes the truth. usage: lin_ext.py ARCH"""
import json, sys, numpy as np, scipy.linalg as sl
from common_ext import setup, masks, OUT, TASKS, save_obj, alpine_archive, FULL_OUT, ZQ

name = sys.argv[1]; D, tr, vd, td, cells = setup(); land = D["land"]
X = D["tp"][:, land].astype(np.float64)
Xtr = alpine_archive(D, tr, name)[:, land].astype(np.float64); mu = Xtr.mean(0); Xc = Xtr - mu
C = Xc.T @ Xc / (len(Xtr) - 1); dC = np.diag(C).copy()
U, s, Vt = np.linalg.svd(Xc, full_matrices=False); L = Vt.T * (s / np.sqrt(len(Xtr) - 1)); del U
ch = json.load(open(f"{FULL_OUT}/archive_choices_{name}.json")); lch = json.load(open(f"{FULL_OUT}/logsk_choices_{name}.json"))
Zl = np.log1p(np.maximum(X, 0)); Za = np.log1p(np.maximum(Xtr, 0)); muz = Za.mean(0); Zc = Za - muz
Cz = Zc.T @ Zc / (len(Za) - 1); dCz = np.diag(Cz).copy(); del Za, Zc, Xc


def gk(Cm, dCm, a, o, mi):
    Aoo = (1 - a) * Cm[np.ix_(o, o)]; Aoo[np.diag_indices(len(o))] = dCm[o]; Aoo += 1e-6 * np.eye(len(o))
    Cmo = (1 - a) * Cm[np.ix_(mi, o)]; G = sl.solve(Aoo, Cmo.T, assume_a="pos").T
    return G, np.maximum(dCm[mi] - (G * Cmo).sum(1), 0)


for task in TASKS:
    a, K, lam, al = ch[task]["sk_shrink"], ch[task]["eof_K"], ch[task]["eof_lambda"], lch[task]["shrink"]
    P, M, E, ML, Y = [], [], [], [], []
    for d in td:
        m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m)
        G, v = gk(C, dC, a, o, mi); p = mu[mi] + G @ (X[d, o] - mu[o])
        P.append(np.maximum(p, 0)); M.append(np.maximum(p[:, None] + np.sqrt(v)[:, None] * ZQ[None], 0))
        Lo = L[o, :K]; c = np.linalg.solve(Lo.T @ Lo + lam * np.eye(K), Lo.T @ (X[d, o] - mu[o]))
        E.append(np.maximum(mu[mi] + L[mi, :K] @ c, 0))
        G, v = gk(Cz, dCz, al, o, mi); zm = muz[mi] + G @ (Zl[d, o] - muz[o])
        ML.append(np.maximum(np.expm1(zm[:, None] + np.sqrt(v)[:, None] * ZQ[None]), 0)); Y.append(X[d, mi])
    save_obj(f"{OUT}/pred_skarchive_{name}_{task}.npy", P); save_obj(f"{OUT}/members_skarchive_{name}_{task}.npy", M)
    save_obj(f"{OUT}/pred_eof_{name}_{task}.npy", E); save_obj(f"{OUT}/members_logsk_{name}_{task}.npy", ML)
    if name == "A3": save_obj(f"{OUT}/truth_{task}.npy", Y)
    print(name, task, "done", flush=True)

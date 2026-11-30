"""Addendum P: 32-member predictive distributions on the test days for the larger archives and Z2, exactly as
../sparse_test/members.py and logsk.py (quantiles at (i - 0.5)/32, clipped at 0).
usage: members_scale.py sk ARCH | logsk ARCH | tabicl ARCH VARIANT TASK | rkb REGION TASK"""
import json, os, sys, time, numpy as np
from scipy.stats import norm
from common_scale import load, split_ids, masks, OUT, TASKS, save_obj, alpine_archive
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sparse_test"))
from archive_feats import Archive
from probscore_lib import crps

Q = (np.arange(1, 33) - 0.5) / 32; ZQ = norm.ppf(Q); mode = sys.argv[1]; t0 = time.time()
D = load(); tr, va, vd, td = split_ids(D); land = D["land"]; cells = np.flatnonzero(land.ravel())


def arch(name):
    AR = alpine_archive(D, tr, name); return AR, Archive(dict(tp=AR, land=land), np.arange(len(AR)))


if mode == "sk":
    name = sys.argv[2]; _, A = arch(name); ch = json.load(open(f"{OUT}/archive_choices_{name}.json"))
    for task in TASKS:
        a = ch[task]["sk_shrink"]; M = []
        for d in td:
            m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m); y = D["tp"][d].ravel()[cells]
            Aoo = (1 - a) * A.C[np.ix_(o, o)]; Aoo[np.diag_indices(len(o))] = A.dC[o]; Aoo += 1e-6 * np.eye(len(o))
            Cmo = (1 - a) * A.C[np.ix_(mi, o)]; G = np.linalg.solve(Aoo, Cmo.T).T
            mu = A.mu[mi] + G @ (y[o] - A.mu[o]); var = np.maximum(A.dC[mi] - (G * Cmo).sum(1), 0)
            M.append(np.maximum(mu[:, None] + np.sqrt(var)[:, None] * ZQ[None], 0))
        save_obj(f"{OUT}/members_skarchive_{name}_{task}.npy", M); print(name, task, "sk done", flush=True)

elif mode == "logsk":
    name = sys.argv[2]; AR, _ = arch(name)
    Z = np.log1p(np.maximum(D["tp"][:, land].astype(np.float64), 0)); Za = np.log1p(np.maximum(AR[:, land].astype(np.float64), 0))
    mu = Za.mean(0); Zc = Za - mu; C = Zc.T @ Zc / (len(Za) - 1); dC = np.diag(C).copy(); del Za, Zc

    def members(d, task, a):
        m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m)
        Aoo = (1 - a) * C[np.ix_(o, o)]; Aoo[np.diag_indices(len(o))] = dC[o]; Aoo += 1e-6 * np.eye(len(o))
        Cmo = (1 - a) * C[np.ix_(mi, o)]; G = np.linalg.solve(Aoo, Cmo.T).T
        zm = mu[mi] + G @ (Z[d, o] - mu[o]); v = np.maximum(dC[mi] - (G * Cmo).sum(1), 0)
        return np.maximum(np.expm1(zm[:, None] + np.sqrt(v)[:, None] * ZQ[None]), 0), D["tp"][d].ravel()[cells][mi]
    ch = {}
    for task in TASKS:
        val = {a: float(np.concatenate([crps(*members(d, task, a)) for d in vd]).mean()) for a in (0.01, 0.03, 0.1, 0.3, 0.6)}
        a = min(val, key=val.get); ch[task] = dict(shrink=a, val_crps={str(k): v for k, v in val.items()})
        save_obj(f"{OUT}/members_logsk_{name}_{task}.npy", [members(d, task, a)[0] for d in td]); print(name, task, ch[task], flush=True)
    json.dump(ch, open(f"{OUT}/logsk_choices_{name}.json", "w"), indent=1)

elif mode == "tabicl":
    from tabicl import TabICLRegressor
    name, variant, task = sys.argv[2:5]; _, A = arch(name)
    F = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells], D["z"].ravel()[cells], A.mu, A.sd, A.L[:, :10]]
    shrink = json.load(open(f"{OUT}/archive_choices_{name}.json"))[task]["sk_shrink"]; M = []
    for d in td:
        m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m); y = D["tp"][d].ravel()[cells]
        Fo, Fm = F[o], F[mi]
        if variant == "archsk": pm, loo = A.sk(y[o], o, mi, shrink); Fo, Fm = np.c_[Fo, loo], np.c_[Fm, pm]
        out = TabICLRegressor(device="cpu", random_state=0).fit(Fo, y[o]).predict(Fm, output_type=["mean", "quantiles"], alphas=list(Q))
        M.append(np.sort(np.maximum(np.asarray(out["quantiles"]).reshape(len(mi), -1), 0), 1)); print(d, f"{time.time() - t0:.0f}s", flush=True)
    save_obj(f"{OUT}/members_tabicl_{variant}_{name}_{task}.npy", M)

elif mode == "rkb":   # Z2: ordinary-kriging Gaussian as ../sparse_test/members.py rk, with the borrowed covariance parameters
    region, task = sys.argv[2], sys.argv[3]
    from scipy.spatial import cKDTree
    from scipy.special import kv, gamma
    pr = json.load(open(f"{OUT}/rk_borrowed_{region}_fit.json"))["median"]; rg, nu, g = pr["range_km"], pr["nu"], pr["nugget_frac"]
    def matern(h, rng_, nu):
        h = np.maximum(h, 1e-9) * np.sqrt(2 * nu) / rng_
        return np.where(h < 1e-8, 1.0, (2 ** (1 - nu) / gamma(nu)) * h ** nu * kv(nu, h))
    XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]; Zc = D["z"].ravel()[cells] / 1000.0
    rs = np.random.default_rng(1); M = []
    for d in td:
        m = masks(D, d, task).ravel()[cells]; o = ~m; y = D["tp"][d].ravel()[cells]
        A_ = np.c_[np.ones(o.sum()), Zc[o]]; beta = np.linalg.lstsq(A_, y[o], rcond=None)[0]; r = y[o] - A_ @ beta
        sub = rs.choice(o.sum(), min(2000, o.sum()), replace=False); xs = XY[o][sub]; H = np.sqrt(((xs[:, None] - xs[None]) ** 2).sum(-1))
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
        M.append(np.maximum(mu[:, None] + np.sqrt(var)[:, None] * ZQ[None], 0))
    save_obj(f"{OUT}/members_rkb_{region}_{task}.npy", M)
print("done", f"{time.time() - t0:.0f}s", flush=True)

"""Addendum B: 32-member predictive representations (quantiles at (i - 0.5)/32, clipped at 0) on the test days.
usage: members.py rk TASK | members.py sk | members.py tabicl VARIANT TASK   (VARIANT: day, arch, archsk)
Each run also checks that its mean reproduces the stored point prediction."""
import json, sys, time, numpy as np
from scipy.stats import norm
from common_sparse import load, split_ids, masks, OUT, TASKS, save_obj

Q = (np.arange(1, 33) - 0.5) / 32; ZQ = norm.ppf(Q)
mode = sys.argv[1]; t0 = time.time()


def check(name, task, means):
    ref = [np.asarray(a, float) for a in np.load(f"{OUT}/pred_{name}_{task}.npy", allow_pickle=True)]
    d = max(float(np.abs(np.maximum(a, 0) - b).max()) for a, b in zip(means, ref)); print(f"{name} {task}: max |mean - stored| {d:.2e}", flush=True)


if mode == "rk":
    task = sys.argv[2]; sys.argv = ["rk.py", "test", task]
    src = open("rk.py").read(); exec(src[:src.index("split, task = sys.argv[1]")])
    rs = np.random.default_rng(1); M, means = [], []
    for d in td:
        m = masks(D, d, task).ravel()[cells]; o = ~m; y = D["tp"][d].ravel()[cells]
        Zc = D["z"].ravel()[cells] / 1000.0
        A_ = np.c_[np.ones(o.sum()), Zc[o]]; beta = np.linalg.lstsq(A_, y[o], rcond=None)[0]; r = y[o] - A_ @ beta
        sub = rs.choice(o.sum(), min(2000, o.sum()), replace=False)
        rg, nu, g = fit(XY[o][sub], r[sub])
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
        means.append(mu); M.append(np.maximum(mu[:, None] + np.sqrt(var)[:, None] * ZQ[None], 0))
        print(d, f"{time.time() - t0:.0f}s", flush=True)
    check("rk_test", task, means); save_obj(f"{OUT}/members_rk_{task}.npy", M)

elif mode == "sk":
    from archive_feats import Archive
    D = load(); tr, va, vd, td = split_ids(D); cells = np.flatnonzero(D["land"].ravel()); A = Archive(D, tr)
    ch = json.load(open(f"{OUT}/archive_choices.json"))
    for task in TASKS:
        a = ch[task]["sk_shrink"]; M, means = [], []
        for d in td:
            m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m); y = D["tp"][d].ravel()[cells]
            Aoo = (1 - a) * A.C[np.ix_(o, o)]; Aoo[np.diag_indices(len(o))] = A.dC[o]; Aoo += 1e-6 * np.eye(len(o))
            Cmo = (1 - a) * A.C[np.ix_(mi, o)]; G = np.linalg.solve(Aoo, Cmo.T).T
            mu = A.mu[mi] + G @ (y[o] - A.mu[o]); var = np.maximum(A.dC[mi] - (G * Cmo).sum(1), 0)
            means.append(mu); M.append(np.maximum(mu[:, None] + np.sqrt(var)[:, None] * ZQ[None], 0))
        check("skarchive", task, means); save_obj(f"{OUT}/members_skarchive_{task}.npy", M)

elif mode == "tabicl":
    from tabicl import TabICLRegressor
    from archive_feats import Archive
    variant, task = sys.argv[2], sys.argv[3]
    D = load(); tr, va, vd, td = split_ids(D); cells = np.flatnonzero(D["land"].ravel()); A = Archive(D, tr)
    F = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells], D["z"].ravel()[cells]]
    if variant != "day": F = np.c_[F, A.mu, A.sd, A.L[:, :10]]
    shrink = json.load(open(f"{OUT}/archive_choices.json"))[task]["sk_shrink"]
    rs = np.random.default_rng(5); M, means = [], []
    for d in td:
        m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m); y = D["tp"][d].ravel()[cells]
        if variant == "day" and len(o) > 4000: o = rs.choice(o, 4000, replace=False)
        Fo, Fm = F[o], F[mi]
        if variant == "archsk": pm, loo = A.sk(y[o], o, mi, shrink); Fo, Fm = np.c_[Fo, loo], np.c_[Fm, pm]
        out = TabICLRegressor(device="cpu", random_state=0).fit(Fo, y[o]).predict(Fm, output_type=["mean", "quantiles"], alphas=list(Q))
        means.append(out["mean"]); M.append(np.sort(np.maximum(np.asarray(out["quantiles"]).reshape(len(mi), -1), 0), 1))
        print(d, f"{time.time() - t0:.0f}s", flush=True)
    name = {"day": "tabicl", "arch": "tabicl_arch", "archsk": "tabicl_archsk"}[variant]
    check(name, task, means); save_obj(f"{OUT}/members_{name}_{task}.npy", M)
print("done", f"{time.time() - t0:.0f}s", flush=True)

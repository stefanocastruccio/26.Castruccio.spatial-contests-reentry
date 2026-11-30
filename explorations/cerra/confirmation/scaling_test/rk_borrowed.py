"""Part Z method Z2: day-only regression kriging (../sparse_test/rk.py, unchanged prediction code) with the Matern range,
smoothness and nugget fraction fixed to the median of the same ML fits on 48 source-region days (first day with
land-mean > 2 mm of each month, 2005-2008; elevation trend by OLS on all land cells; Matern fit on 2,000 random land cells).
usage: rk_borrowed.py fit REGION   |   rk_borrowed.py pred REGION val|test TASK"""
import json, sys, numpy as np, scipy.linalg as sl
from scipy.optimize import minimize
from scipy.special import kv, gamma
from scipy.spatial import cKDTree
from common_scale import load, split_ids, masks, OUT, save_obj, source


def matern(h, rng_, nu):  # copied from ../sparse_test/rk.py
    h = np.maximum(h, 1e-9) * np.sqrt(2 * nu) / rng_
    return np.where(h < 1e-8, 1.0, (2 ** (1 - nu) / gamma(nu)) * h ** nu * kv(nu, h))


def fit(xy, r):  # copied from ../sparse_test/rk.py
    H = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)); n = len(r)

    def nll(p):
        rg, nu, g = np.exp(p[0]), 0.2 + 2.3 / (1 + np.exp(-p[1])), 1 / (1 + np.exp(-p[2]))
        K = (1 - g) * matern(H, rg, nu) + g * np.eye(n)
        try: c = sl.cho_factor(K + 1e-8 * np.eye(n))
        except np.linalg.LinAlgError: return 1e10
        q = r @ sl.cho_solve(c, r); return 0.5 * (n * np.log(q / n) + 2 * np.log(np.diag(c[0])).sum())
    best = min((minimize(nll, [np.log(r0), 0.0, -1.0], method="Nelder-Mead", options=dict(maxiter=150)) for r0 in (20, 80)),
               key=lambda o: o.fun)
    p = best.x; return np.exp(p[0]), 0.2 + 2.3 / (1 + np.exp(-p[1])), 1 / (1 + np.exp(-p[2]))


mode, region = sys.argv[1], sys.argv[2]
if mode == "fit":
    S = source(region); land = S["land"]; cells = np.flatnonzero(land.ravel())
    XY = np.c_[S["xkm"].ravel()[cells], S["ykm"].ravel()[cells]]; Z = S["z"].ravel()[cells] / 1000.0
    days = []
    for yr in range(2005, 2009):
        for mo in range(1, 13):
            idx = [i for i, d in enumerate(S["dates"]) if d.startswith(f"{yr}-{mo:02d}") and S["tp"][i][land].mean() > 2.0]
            days += idx[:1]
    rs = np.random.default_rng(0); jobs = []
    for d in days:  # residuals and subsets drawn in day order, as a sequential loop would; fits then run in parallel
        y = S["tp"][d].ravel()[cells]; A = np.c_[np.ones(len(y)), Z]; r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        sub = rs.choice(len(y), min(2000, len(y)), replace=False); jobs.append((XY[sub], r[sub]))
    from joblib import Parallel, delayed
    P = Parallel(n_jobs=int(__import__("os").environ.get("NJ", "1")), verbose=5)(delayed(fit)(a, b) for a, b in jobs)
    for d, q in zip(days, P): print(S["dates"][d], [round(float(v), 3) for v in q], flush=True)
    P = np.array(P); med = np.median(P, 0)
    json.dump(dict(days=[str(S["dates"][d]) for d in days], fits=P.tolist(),
                   median=dict(range_km=float(med[0]), nu=float(med[1]), nugget_frac=float(med[2]))),
              open(f"{OUT}/rk_borrowed_{region}_fit.json", "w"), indent=1)
    print("median", med, flush=True); sys.exit()

split, task = sys.argv[3], sys.argv[4]
pr = json.load(open(f"{OUT}/rk_borrowed_{region}_fit.json"))["median"]; rg, nu, g = pr["range_km"], pr["nu"], pr["nugget_frac"]
D = load(); tr, va, vd, td = split_ids(D); land = D["land"]; cells = np.flatnonzero(land.ravel())
XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]; Z = D["z"].ravel()[cells] / 1000.0
days = vd if split == "val" else td


def predict(d):  # ../sparse_test/rk.py predict with the covariance parameters fixed
    m = masks(D, d, task).ravel()[cells]; o = ~m; y = D["tp"][d].ravel()[cells]
    A = np.c_[np.ones(o.sum()), Z[o]]; beta = np.linalg.lstsq(A, y[o], rcond=None)[0]; r = y[o] - A @ beta
    k = min(150, int(o.sum())); tree = cKDTree(XY[o]); _, J = tree.query(XY[m], k=k)
    J = J.reshape(len(J), k); Xm = XY[m]; pred = np.empty(m.sum())
    for s in range(0, len(J), 1000):
        Jc = J[s:s + 1000]; P = XY[o][Jc]; n = len(Jc)
        Hs = np.sqrt(((P[:, :, None] - P[:, None]) ** 2).sum(-1)); h0 = np.sqrt(((Xm[s:s + n][:, None] - P) ** 2).sum(-1))
        K = (1 - g) * matern(Hs, rg, nu) + g * np.eye(k); k0 = (1 - g) * matern(h0, rg, nu)
        Ka = np.zeros((n, k + 1, k + 1)); Ka[:, :k, :k] = K; Ka[:, :k, k] = 1; Ka[:, k, :k] = 1
        b = np.c_[k0, np.ones(n)]; w = np.linalg.solve(Ka, b[:, :, None])[:, :k, 0]
        pred[s:s + n] = np.c_[np.ones(n), Z[m][s:s + n]] @ beta + (w * r[Jc]).sum(1)
    return np.maximum(pred, 0), y[m]


res = [predict(d) for d in days]
save_obj(f"{OUT}/pred_rkb_{region}_{split}_{task}.npy", [p for p, _ in res])
rm = float(np.sqrt(np.mean(np.concatenate([(p - y) ** 2 for p, y in res]))))
json.dump({"rmse": rm}, open(f"{OUT}/rkb_{region}_{split}_{task}.json", "w")); print(split, task, round(rm, 3), "done", flush=True)

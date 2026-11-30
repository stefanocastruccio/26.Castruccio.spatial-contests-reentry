"""Method 1: regression kriging on the day alone (elevation trend + Matern GP on residuals, ML on up to 2,000 cells,
local ordinary kriging of the residuals from the 150 nearest observed cells). Run on the 2018 validation days and
the 2019 test days."""
import sys, json, numpy as np, scipy.linalg as sl
from scipy.optimize import minimize
from scipy.special import kv, gamma
from scipy.spatial import cKDTree
from common import load, split_ids, masks, OUT

D = load(); tr, va, vd, td = split_ids(D); land = D["land"]
cells = np.flatnonzero(land.ravel())
XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]; Z = D["z"].ravel()[cells] / 1000.0


def matern(h, rng_, nu):
    h = np.maximum(h, 1e-9) * np.sqrt(2 * nu) / rng_
    return np.where(h < 1e-8, 1.0, (2 ** (1 - nu) / gamma(nu)) * h ** nu * kv(nu, h))


def fit(xy, r):
    H = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)); n = len(r)

    def nll(p):
        rg, nu, g = np.exp(p[0]), 0.2 + 2.3 / (1 + np.exp(-p[1])), 1 / (1 + np.exp(-p[2]))
        K = (1 - g) * matern(H, rg, nu) + g * np.eye(n)
        try: c = sl.cho_factor(K + 1e-8 * np.eye(n))
        except np.linalg.LinAlgError: return 1e10
        q = r @ sl.cho_solve(c, r); return 0.5 * (n * np.log(q / n) + 2 * np.log(np.diag(c[0])).sum())
    best = min((minimize(nll, [np.log(r0), 0.0, -1.0], method="Nelder-Mead", options=dict(maxiter=150)) for r0 in (20, 80)),
               key=lambda o: o.fun)
    p = best.x; rg, nu, g = np.exp(p[0]), 0.2 + 2.3 / (1 + np.exp(-p[1])), 1 / (1 + np.exp(-p[2]))
    return rg, nu, g


def predict(d, task, rs):
    m = masks(D, d, task).ravel()[cells]; o = ~m; y = D["tp"][d].ravel()[cells]
    A = np.c_[np.ones(o.sum()), Z[o]]; beta = np.linalg.lstsq(A, y[o], rcond=None)[0]; r = y[o] - A @ beta
    sub = rs.choice(o.sum(), min(2000, o.sum()), replace=False)
    rg, nu, g = fit(XY[o][sub], r[sub])
    tree = cKDTree(XY[o]); _, J = tree.query(XY[m], k=150); P = XY[o][J]
    Hs = np.sqrt(((P[:, :, None] - P[:, None]) ** 2).sum(-1)); h0 = np.sqrt(((XY[m][:, None] - P) ** 2).sum(-1))
    K = (1 - g) * matern(Hs, rg, nu) + g * np.eye(150); k0 = (1 - g) * matern(h0, rg, nu)
    n = len(J); Ka = np.zeros((n, 151, 151)); Ka[:, :150, :150] = K; Ka[:, :150, 150] = 1; Ka[:, 150, :150] = 1
    b = np.c_[k0, np.ones(n)]; w = np.linalg.solve(Ka, b[:, :, None])[:, :150, 0]
    pred = np.c_[np.ones(m.sum()), Z[m]] @ beta + (w * r[J]).sum(1)
    return np.maximum(pred, 0), y[m], dict(range_km=float(rg), nu=float(nu), nugget_frac=float(g))


split, task = sys.argv[1], sys.argv[2]; days = vd if split == "val" else td
rs = np.random.default_rng(0 if split == "val" else 1); out = {}
for _ in [0]:
    for _ in [0]:
        res = [predict(d, task, rs) for d in days]
        np.save(f"{OUT}/pred_rk_{split}_{task}.npy", np.array([p for p, _, _ in res], dtype=object), allow_pickle=True)
        out[f"{split}_{task}"] = dict(rmse=float(np.sqrt(np.mean(np.concatenate([(p - y) ** 2 for p, y, _ in res])))),
                                    params=[q for _, _, q in res])
        print(split, task, round(out[f"{split}_{task}"]["rmse"], 3), flush=True)
json.dump(out, open(f"{OUT}/rk_{split}_{task}.json", "w"), indent=1)
print("done", flush=True)

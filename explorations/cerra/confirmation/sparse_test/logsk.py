"""Addendum C method 9: log-scale (transformed-Gaussian) simple kriging with the archive covariance of z = log(1 + mm).
Shrinkage per task chosen on the 2018 validation days by mean fair CRPS (mm). Writes members_logsk_{task}.npy,
pred_logsk_{task}.npy and logsk_choices.json."""
import json, time, numpy as np
from scipy.stats import norm
from common_sparse import load, split_ids, masks, OUT, TASKS, save_obj
from probscore_lib import crps

Q = (np.arange(1, 33) - 0.5) / 32; ZQ = norm.ppf(Q); GRID = (0.01, 0.03, 0.1, 0.3, 0.6); t0 = time.time()
D = load(); tr, va, vd, td = split_ids(D); cells = np.flatnonzero(D["land"].ravel())
Z = np.log1p(np.maximum(D["tp"][:, D["land"]].astype(np.float64), 0))
mu = Z[tr].mean(0); Zc = Z[tr] - mu; C = Zc.T @ Zc / (len(tr) - 1); dC = np.diag(C).copy()


def members(d, task, a):
    m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m)
    Aoo = (1 - a) * C[np.ix_(o, o)]; Aoo[np.diag_indices(len(o))] = dC[o]; Aoo += 1e-6 * np.eye(len(o))
    Cmo = (1 - a) * C[np.ix_(mi, o)]; G = np.linalg.solve(Aoo, Cmo.T).T
    zm = mu[mi] + G @ (Z[d, o] - mu[o]); v = np.maximum(dC[mi] - (G * Cmo).sum(1), 0)
    M = np.maximum(np.expm1(zm[:, None] + np.sqrt(v)[:, None] * ZQ[None]), 0)
    return M, D["tp"][d].ravel()[cells][mi]


choices = {}
for task in TASKS:
    val = {}
    for a in GRID:
        s = [crps(*members(d, task, a)) for d in vd]; val[a] = float(np.concatenate(s).mean())
    a = min(val, key=val.get); choices[task] = dict(shrink=a, val_crps={str(k): v for k, v in val.items()})
    out = [members(d, task, a) for d in td]
    save_obj(f"{OUT}/members_logsk_{task}.npy", [M for M, _ in out]); save_obj(f"{OUT}/pred_logsk_{task}.npy", [M.mean(1) for M, _ in out])
    rmse = float(np.sqrt(np.mean(np.concatenate([(M.mean(1) - y) ** 2 for M, y in out]))))
    choices[task]["test_rmse_info"] = rmse
    print(task, "validation CRPS", {k: round(v, 4) for k, v in val.items()}, "-> shrink", a, f"; test RMSE (info) {rmse:.3f}", f"{time.time() - t0:.0f}s", flush=True)
json.dump(choices, open(f"{OUT}/logsk_choices.json", "w"), indent=1)

"""(post hoc): validation CRPS of log-scale archive SK (../full_test/members_scale.py logsk, same members, same
validation days and shrinkage grid) under the fair ensemble estimator (check against the stored
../full_test/out/logsk_choices_ARCH.json) and the quantile-score approximation (crps_qs.py). Nothing refitted; the stored
shrink is not changed. also the exact CRPS of the log-censored Gaussian (crps_qs.crps_exact). Writes out/logsk_val_qs_ARCH.json. usage: logsk_val_qs.py ARCH"""
import json, sys, numpy as np
from common_ext import setup, masks, OUT, TASKS, alpine_archive, FULL_OUT, ZQ
from crps_qs import crps_qs, crps_fair, crps_exact

name = sys.argv[1]; D, tr, vd, td, cells = setup(); land = D["land"]; AR = alpine_archive(D, tr, name)
Z = np.log1p(np.maximum(D["tp"][:, land].astype(np.float64), 0)); Za = np.log1p(np.maximum(AR[:, land].astype(np.float64), 0)); del AR
mu = Za.mean(0); Zc = Za - mu; C = Zc.T @ Zc / (len(Za) - 1); dC = np.diag(C).copy(); del Za, Zc


def members(d, task, a):  # ../full_test/members_scale.py logsk, unchanged
    m = masks(D, d, task).ravel()[cells]; o = np.flatnonzero(~m); mi = np.flatnonzero(m)
    Aoo = (1 - a) * C[np.ix_(o, o)]; Aoo[np.diag_indices(len(o))] = dC[o]; Aoo += 1e-6 * np.eye(len(o))
    Cmo = (1 - a) * C[np.ix_(mi, o)]; G = np.linalg.solve(Aoo, Cmo.T).T
    zm = mu[mi] + G @ (Z[d, o] - mu[o]); v = np.maximum(dC[mi] - (G * Cmo).sum(1), 0)
    return np.maximum(np.expm1(zm[:, None] + np.sqrt(v)[:, None] * ZQ[None]), 0), D["tp"][d].ravel()[cells][mi]


stored = json.load(open(f"{FULL_OUT}/logsk_choices_{name}.json")); out = {}
for task in TASKS:
    fair, qs, ex = {}, {}, {}
    for a in (0.01, 0.03, 0.1, 0.3, 0.6):
        mm = [members(d, task, a) for d in vd]
        fair[str(a)] = float(np.concatenate([crps_fair(*x) for x in mm]).mean()); qs[str(a)] = float(np.concatenate([crps_qs(*x) for x in mm]).mean())
        ex[str(a)] = float(np.concatenate([crps_exact("logsk_", *x)[0] for x in mm]).mean())   #
    dev = max(abs(fair[k] - stored[task]["val_crps"][k]) for k in fair)
    out[task] = dict(stored_shrink=stored[task]["shrink"], val_crps_fair=fair, val_crps_qs=qs, val_crps_exact=ex, max_abs_diff_fair_vs_stored=dev,
                     shrink_by_qs=float(min(qs, key=qs.get)))
    print(name, task, out[task], flush=True)
json.dump(out, open(f"{OUT}/logsk_val_qs_{name}.json", "w"), indent=1)

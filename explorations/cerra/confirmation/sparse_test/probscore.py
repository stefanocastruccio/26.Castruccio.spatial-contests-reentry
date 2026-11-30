"""Addendum B: CRPS (fair ensemble estimator) and Brier scores (10 mm, 25 mm) with the block bootstrap of score.py."""
import json, os, numpy as np
from sklearn.cluster import KMeans
from common_sparse import load, split_ids, masks, OUT, TASKS

D = load(); tr, va, vd, td = split_ids(D); cells = np.flatnonzero(D["land"].ravel())
XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]
NAMES = dict(rk="Regression kriging (day only)", skarchive="Simple kriging, archive covariance", tabicl="TabICL",
             tabicl_arch="TabICL, archive features", tabicl_archsk="TabICL, archive features + archive SK",
             diffusion="Conditional diffusion (archive)", logsk="Log-scale simple kriging, archive covariance")
REF = os.environ.get("REF", "skarchive")  # Addendum C: REF=logsk writes the second set of tables
SUF = "" if REF == "skarchive" else f"_vs_{REF}"


def crps(X, y):  # X (n, m) sorted members, y (n,)
    m = X.shape[1]; i = np.arange(1, m + 1)
    return np.abs(X - y[:, None]).mean(1) - (X * (2 * i - m - 1)).sum(1) / (m * (m - 1))


res = {}
for task in TASKS:
    y = [np.asarray(a, float) for a in np.load(f"{OUT}/truth_{task}.npy", allow_pickle=True)]
    groups = []
    for i, d in enumerate(td):
        lab = KMeans(10, n_init=4, random_state=0).fit_predict(XY[masks(D, d, task).ravel()[cells]])
        groups += [(i, np.flatnonzero(lab == g)) for g in range(10)]
    cnt = np.array([len(j) for _, j in groups]); B = np.random.default_rng(0).integers(0, len(groups), (10_000, len(groups)))
    S = {}
    for k in NAMES:
        f = f"{OUT}/members_{k}_{task}.npy"
        if not os.path.exists(f): continue
        M = [np.sort(np.asarray(a, float), 1) for a in np.load(f, allow_pickle=True)]
        sc = {"CRPS": [crps(M[i], y[i]) for i in range(len(y))]}
        for thr in (10, 25): sc[f"Brier>{thr}mm"] = [((M[i] > thr).mean(1) - (y[i] > thr)) ** 2 for i in range(len(y))]
        S[k] = {s: np.array([v[i][j].sum() for i, j in groups]) for s, v in sc.items()}
    res[task] = {}
    for s in S[REF]:
        ref0 = S[REF][s].sum() / cnt.sum(); res[task][s] = {}
        for k in S:
            v = S[k][s]; m0 = v.sum() / cnt.sum(); lo, hi = np.percentile((v[B].sum(1) / cnt[B].sum(1)) / ref0, [2.5, 97.5])
            verdict = "reference" if k == REF else ("beats kriging" if hi < 1 else "kriging better" if lo > 1 else "not separated")
            res[task][s][k] = dict(name=NAMES[k], score=m0, ratio=m0 / ref0, ci=[lo, hi], verdict=verdict)
json.dump(res, open(f"{OUT}/probscores{SUF}.json", "w"), indent=1)
for task, r in res.items():
    for s, rr in r.items():
        print(f"\n{task} {s} (reference: {NAMES[REF]})")
        for k, v in sorted(rr.items(), key=lambda kv: kv[1]["score"]):
            print(f"  {v['name']:38s} {v['score']:.4f}  ratio {v['ratio']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]  {v['verdict']}")

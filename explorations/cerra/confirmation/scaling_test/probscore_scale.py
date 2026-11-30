"""Addendum P scores: fair CRPS and Brier (10, 25 mm) with the block bootstrap of ../sparse_test/probscore.py.
Part S per archive: reference log-scale archive SK. Part Z: reference day-only RK."""
import json, os, numpy as np
from sklearn.cluster import KMeans
from common_scale import load, split_ids, masks, OUT, TASKS, SPARSE_OUT

D = load(); tr, va, vd, td = split_ids(D); cells = np.flatnonzero(D["land"].ravel())
XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]
def crps(X, y):
    m = X.shape[1]; i = np.arange(1, m + 1); return np.abs(X - y[:, None]).mean(1) - (X * (2 * i - m - 1)).sum(1) / (m * (m - 1))
def ld(f): return [np.sort(np.asarray(a, float), 1) for a in np.load(f, allow_pickle=True)] if os.path.exists(f) else None
DS = os.environ.get("DIFF_SUFFIX", "_fix")
res = {}
for task in TASKS:
    y = [np.asarray(a, float) for a in np.load(f"{SPARSE_OUT}/truth_{task}.npy", allow_pickle=True)]
    F = {"rk": f"{SPARSE_OUT}/members_rk_{task}.npy", "tabicl": f"{SPARSE_OUT}/members_tabicl_{task}.npy",
         "skarchive_A3": f"{SPARSE_OUT}/members_skarchive_{task}.npy", "logsk_A3": f"{SPARSE_OUT}/members_logsk_{task}.npy",
         "tabicl_arch_A3": f"{SPARSE_OUT}/members_tabicl_arch_{task}.npy", "tabicl_archsk_A3": f"{SPARSE_OUT}/members_tabicl_archsk_{task}.npy"}
    for a in ("A12", "A28"):
        F[f"skarchive_{a}"] = f"{OUT}/members_skarchive_{a}_{task}.npy"; F[f"logsk_{a}"] = f"{OUT}/members_logsk_{a}_{task}.npy"
        for v in ("arch", "archsk"): F[f"tabicl_{v}_{a}"] = f"{OUT}/members_tabicl_{v}_{a}_{task}.npy"
    for t in ("A3", "A12", "A28", "A28_nosk", "carpathians_nosk", "pyrenees_nosk"): F[f"diffusion_{t}"] = f"{OUT}/members_diffusion_{t}{DS}_{task}.npy"
    for r in ("carpathians", "pyrenees"): F[f"rkb_{r}"] = f"{OUT}/members_rkb_{r}_{task}.npy"
    groups = []
    for i, d in enumerate(td):
        lab = KMeans(10, n_init=4, random_state=0).fit_predict(XY[masks(D, d, task).ravel()[cells]])
        groups += [(i, np.flatnonzero(lab == g)) for g in range(10)]
    cnt = np.array([len(j) for _, j in groups]); B = np.random.default_rng(0).integers(0, len(groups), (10_000, len(groups)))
    S = {}
    for k, f in F.items():
        M = ld(f)
        if M is None: continue
        sc = {"CRPS": [crps(M[i], y[i]) for i in range(len(y))]}
        for thr in (10, 25): sc[f"Brier>{thr}"] = [((M[i] > thr).mean(1) - (y[i] > thr)) ** 2 for i in range(len(y))]
        S[k] = {s: np.array([v[i][j].sum() for i, j in groups]) for s, v in sc.items()}
    def cmp(k, r, s):
        v, w = S[k][s], S[r][s]; m0, r0 = v.sum() / cnt.sum(), w.sum() / cnt.sum()
        if k == r: return dict(score=m0, txt="reference")
        lo, hi = np.percentile((v[B].sum(1) / cnt[B].sum(1)) / r0, [2.5, 97.5])
        return dict(score=m0, txt=f"{m0 / r0:.3f} [{lo:.3f}, {hi:.3f}] " + ("beats ref" if hi < 1 else "ref better" if lo > 1 else "not separated"))
    out = {}
    for s in ("CRPS", "Brier>10", "Brier>25"):
        out[s] = {}
        for a in ("A3", "A12", "A28"):
            ref = f"logsk_{a}"
            if ref in S: out[s][a] = {k: cmp(k, ref, s) for k in ["rk", f"skarchive_{a}", ref, f"tabicl_arch_{a}", f"tabicl_archsk_{a}", f"diffusion_{a}"] if k in S}
        out[s]["Z"] = {k: cmp(k, "rk", s) for k in ["rk", "rkb_carpathians", "rkb_pyrenees", "tabicl", "diffusion_carpathians_nosk", "diffusion_pyrenees_nosk", "diffusion_A28_nosk", "logsk_A3"] if k in S}
    res[task] = out
json.dump(res, open(f"{OUT}/probscores.json", "w"), indent=1, default=float)
for task, o in res.items():
    for s, oo in o.items():
        print(f"\n===== {task} {s}")
        for part, rows in oo.items():
            print(f"  {part} (reference {'day-only RK' if part == 'Z' else 'log-scale archive SK ' + part})")
            for k, r in sorted(rows.items(), key=lambda kv: kv[1]["score"]): print(f"    {k:26s} {r['score']:.4f}  {r['txt']}")

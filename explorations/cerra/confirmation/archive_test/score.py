"""Scores and the decision rule of DESIGN.md."""
import json, os, numpy as np
from sklearn.cluster import KMeans
from common import load, split_ids, masks, OUT

D = load(); tr, va, vd, td = split_ids(D); land = D["land"]; cells = np.flatnonzero(land.ravel())
XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]
ch = json.load(open(f"{OUT}/archive_choices.json"))
NAMES = dict(rk="Regression kriging (day only)", skarchive="Simple kriging, archive covariance", eof="EOF reconstruction",
             unet="U-Net inpainting", tabicl="TabICL")
res = {}
for task in ("blocks", "random"):
    y = [np.asarray(a, float) for a in np.load(f"{OUT}/truth_{task}.npy", allow_pickle=True)]
    P = {}
    for k in NAMES:
        f = f"{OUT}/pred_{k}_test_{task}.npy" if k == "rk" else f"{OUT}/pred_{k}_{task}.npy"
        if os.path.exists(f): P[k] = [np.asarray(a, float) for a in np.load(f, allow_pickle=True)]
    rk_val = json.load(open(f"{OUT}/rk_val_{task}.json"))[f"val_{task}"]["rmse"]
    ref = "rk" if rk_val <= ch[task]["sk_val_rmse"] else "skarchive"
    # blocks: 10 k-means groups of the withheld cells of each test day
    groups = []
    for i, d in enumerate(td):
        m = masks(D, d, task).ravel()[cells]
        lab = KMeans(10, n_init=4, random_state=0).fit_predict(XY[m])
        groups += [(i, np.flatnonzero(lab == g)) for g in range(10)]
    def sse(p, idx): return np.array([((p[i][j] - y[i][j]) ** 2).sum() for i, j in idx])
    cnt = np.array([len(j) for _, j in groups])
    rng = np.random.default_rng(0); B = rng.integers(0, len(groups), (10_000, len(groups)))
    ref_rmse = np.sqrt(sse(P[ref], groups).sum() / cnt.sum())
    res[task] = dict(reference=ref, rk_val_rmse=rk_val, sk_val_rmse=ch[task]["sk_val_rmse"], methods={})
    for k, p in P.items():
        s = sse(p, groups); rmse = np.sqrt(s.sum() / cnt.sum())
        mae = np.mean(np.concatenate([np.abs(p[i] - y[i]) for i in range(len(y))]))
        boot = np.sqrt(s[B].sum(1) / cnt[B].sum(1)) / ref_rmse
        lo, hi = np.percentile(boot, [2.5, 97.5])
        verdict = "reference" if k == ref else ("beats kriging" if hi < 1 else "kriging better" if lo > 1 else "not separated")
        res[task]["methods"][k] = dict(name=NAMES[k], rmse=rmse, mae=mae, ratio=rmse / ref_rmse, ci=[lo, hi], verdict=verdict)
json.dump(res, open(f"{OUT}/scores.json", "w"), indent=1)
for task, r in res.items():
    print(f"\n{task}: reference = {NAMES[r['reference']]} (validation RMSE: RK {r['rk_val_rmse']:.3f}, SK {r['sk_val_rmse']:.3f})")
    for k, v in sorted(r["methods"].items(), key=lambda kv: kv[1]["rmse"]):
        print(f"  {v['name']:38s} RMSE {v['rmse']:.3f}  MAE {v['mae']:.3f}  ratio {v['ratio']:.3f} "
              f"[{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]  {v['verdict']}")

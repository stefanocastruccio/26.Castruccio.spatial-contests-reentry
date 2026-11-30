"""Scores and the decision rule of DESIGN.md: primary reference = better of RK and archive SK on validation (kriging);
secondary reference = better of archive SK and EOF on validation (global linear), for U-Net and TabICL."""
import json, os, numpy as np
from sklearn.cluster import KMeans
from common_sparse import load, split_ids, masks, OUT, TASKS

D = load(); tr, va, vd, td = split_ids(D); land = D["land"]; cells = np.flatnonzero(land.ravel())
XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]
ch = json.load(open(f"{OUT}/archive_choices.json"))
NAMES = dict(rk="Regression kriging (day only)", skarchive="Simple kriging, archive covariance", eof="EOF reconstruction",
             unet="U-Net inpainting", tabicl="TabICL", tabicl_arch="TabICL, archive features",
             tabicl_archsk="TabICL, archive features + archive SK", diffusion="Conditional diffusion (archive)")
res = {}
for task in TASKS:
    y = [np.asarray(a, float) for a in np.load(f"{OUT}/truth_{task}.npy", allow_pickle=True)]
    P = {}
    for k in NAMES:
        f = f"{OUT}/pred_{k}_test_{task}.npy" if k == "rk" else f"{OUT}/pred_{k}_{task}.npy"
        if os.path.exists(f): P[k] = [np.asarray(a, float) for a in np.load(f, allow_pickle=True)]
    rk_val = json.load(open(f"{OUT}/rk_val_{task}.json"))[f"val_{task}"]["rmse"]
    ref = "rk" if rk_val <= ch[task]["sk_val_rmse"] else "skarchive"
    ref2 = "skarchive" if ch[task]["sk_val_rmse"] <= ch[task]["eof_val_rmse"] else "eof"
    groups = []
    for i, d in enumerate(td):
        m = masks(D, d, task).ravel()[cells]
        lab = KMeans(10, n_init=4, random_state=0).fit_predict(XY[m])
        groups += [(i, np.flatnonzero(lab == g)) for g in range(10)]
    def sse(p, idx): return np.array([((p[i][j] - y[i][j]) ** 2).sum() for i, j in idx])
    cnt = np.array([len(j) for _, j in groups])
    rng = np.random.default_rng(0); B = rng.integers(0, len(groups), (10_000, len(groups)))
    rmse0 = {k: np.sqrt(sse(p, groups).sum() / cnt.sum()) for k, p in P.items()}
    res[task] = dict(reference=ref, global_linear_reference=ref2, rk_val_rmse=rk_val, sk_val_rmse=ch[task]["sk_val_rmse"],
                     eof_val_rmse=ch[task]["eof_val_rmse"], methods={})
    for k, p in P.items():
        s = sse(p, groups); boot_rmse = np.sqrt(s[B].sum(1) / cnt[B].sum(1))
        mae = np.mean(np.concatenate([np.abs(p[i] - y[i]) for i in range(len(y))]))
        def rule(r, me, word):
            lo, hi = np.percentile(boot_rmse / rmse0[r], [2.5, 97.5])
            v = "reference" if me == r else (f"beats {word}" if hi < 1 else f"{word} better" if lo > 1 else "not separated")
            return dict(ratio=rmse0[k] / rmse0[r], ci=[lo, hi], verdict=v)
        e = dict(name=NAMES[k], rmse=rmse0[k], mae=mae, vs_kriging=rule(ref, k, "kriging"))
        if k in ("unet", "tabicl", "tabicl_arch", "tabicl_archsk", "diffusion") and ref2 in P: e["vs_global_linear"] = rule(ref2, k, "global linear")
        res[task]["methods"][k] = e
json.dump(res, open(f"{OUT}/scores.json", "w"), indent=1)
for task, r in res.items():
    print(f"\n{task}: kriging reference = {NAMES[r['reference']]} (validation RMSE: RK {r['rk_val_rmse']:.3f}, "
          f"SK {r['sk_val_rmse']:.3f}); global linear reference = {NAMES[r['global_linear_reference']]} "
          f"(validation RMSE: SK {r['sk_val_rmse']:.3f}, EOF {r['eof_val_rmse']:.3f})")
    for k, v in sorted(r["methods"].items(), key=lambda kv: kv[1]["rmse"]):
        a = v["vs_kriging"]
        line = (f"  {v['name']:38s} RMSE {v['rmse']:.3f}  MAE {v['mae']:.3f}  vs kriging {a['ratio']:.3f} "
                f"[{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] {a['verdict']}")
        if "vs_global_linear" in v:
            b = v["vs_global_linear"]; line += f"; vs global linear {b['ratio']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}] {b['verdict']}"
        print(line)

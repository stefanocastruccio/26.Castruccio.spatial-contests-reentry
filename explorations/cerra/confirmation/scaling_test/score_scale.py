"""Scores of DESIGN.md: block bootstrap and decision rule exactly as ../sparse_test/score.py (same groups, same 10,000
resamples). Part S: per archive, kriging reference = better on validation of day-only RK and S1; global linear = better
of S1 and S2. Part Z: reference = day-only RK; S1 at A3 also shown as a second reference."""
import json, os, numpy as np
from sklearn.cluster import KMeans
from common_scale import load, split_ids, masks, OUT, TASKS, SPARSE_OUT

D = load(); tr, va, vd, td = split_ids(D); land = D["land"]; cells = np.flatnonzero(land.ravel())
XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]
ld = lambda f: [np.asarray(a, float) for a in np.load(f, allow_pickle=True)] if os.path.exists(f) else None


def preds(task):
    P = {"rk": ld(f"{SPARSE_OUT}/pred_rk_test_{task}.npy"), "tabicl": ld(f"{SPARSE_OUT}/pred_tabicl_{task}.npy")}
    for a in ("A3", "A12", "A28"):
        for k in ("skarchive", "eof"): P[f"{k}_{a}"] = ld(f"{OUT}/pred_{k}_{a}_{task}.npy")
    for k in ("tabicl_arch", "tabicl_archsk"):
        P[f"{k}_A3"] = ld(f"{SPARSE_OUT}/pred_{k}_{task}.npy")
        for a in ("A12", "A28"): P[f"{k}_{a}"] = ld(f"{OUT}/pred_{k}_{a}_{task}.npy")
    P["diffusion_A3"] = ld(f"{SPARSE_OUT}/pred_diffusion_{task}.npy")
    for t in ("A3", "A12", "A28", "A28_nosk", "carpathians_nosk", "pyrenees_nosk"): P[f"diffusion_{t}_fix"] = ld(f"{OUT}/pred_diffusion_{t}_fix_{task}.npy")
    for t in ("A12", "A28", "A28_nosk", "carpathians_nosk", "pyrenees_nosk"): P[f"diffusion_{t}"] = ld(f"{OUT}/pred_diffusion_{t}_{task}.npy")
    for r in ("carpathians", "pyrenees"): P[f"rkb_{r}"] = ld(f"{OUT}/pred_rkb_{r}_test_{task}.npy")
    return {k: v for k, v in P.items() if v is not None}


res = {}
for task in TASKS:
    y = [np.asarray(a, float) for a in np.load(f"{SPARSE_OUT}/truth_{task}.npy", allow_pickle=True)]
    P = preds(task); groups = []
    for i, d in enumerate(td):
        m = masks(D, d, task).ravel()[cells]; lab = KMeans(10, n_init=4, random_state=0).fit_predict(XY[m])
        groups += [(i, np.flatnonzero(lab == g)) for g in range(10)]
    sse = lambda p: np.array([((p[i][j] - y[i][j]) ** 2).sum() for i, j in groups])
    cnt = np.array([len(j) for _, j in groups]); B = np.random.default_rng(0).integers(0, len(groups), (10_000, len(groups)))
    SS = {k: sse(p) for k, p in P.items()}; R0 = {k: np.sqrt(s.sum() / cnt.sum()) for k, s in SS.items()}

    def rule(k, r):
        if k == r: return "reference"
        lo, hi = np.percentile(np.sqrt(SS[k][B].sum(1) / cnt[B].sum(1)) / R0[r], [2.5, 97.5])
        v = "beats ref" if hi < 1 else "ref better" if lo > 1 else "not separated"
        return f"{R0[k] / R0[r]:.3f} [{lo:.3f}, {hi:.3f}] {v}"
    rk_val = json.load(open(f"{SPARSE_OUT}/rk_val_{task}.json"))[f"val_{task}"]["rmse"]
    out = {"S": {}, "Z": {}}
    for a in ("A3", "A12", "A28"):
        f = f"{OUT}/archive_choices_{a}.json"
        if not os.path.exists(f): continue
        ch = json.load(open(f))[task]; ref = "rk" if rk_val <= ch["sk_val_rmse"] else f"skarchive_{a}"
        ref2 = f"skarchive_{a}" if ch["sk_val_rmse"] <= ch["eof_val_rmse"] else f"eof_{a}"
        rows = {}
        for k in ["rk", f"skarchive_{a}", f"eof_{a}", f"tabicl_arch_{a}", f"tabicl_archsk_{a}", f"diffusion_{a}", f"diffusion_{a}_fix"]:
            if k in P: rows[k] = dict(rmse=float(R0[k]), vs_kriging=rule(k, ref), vs_global_linear=rule(k, ref2) if k.startswith(("tabicl", "diffusion")) else "")
        out["S"][a] = dict(kriging_ref=ref, global_linear_ref=ref2, choices=ch, rows=rows)
    for k in ["rk", "rkb_carpathians", "rkb_pyrenees", "diffusion_carpathians_nosk", "diffusion_pyrenees_nosk", "diffusion_A28_nosk", "diffusion_carpathians_nosk_fix", "diffusion_pyrenees_nosk_fix", "diffusion_A28_nosk_fix", "tabicl", "skarchive_A3"]:
        if k in P: out["Z"][k] = dict(rmse=float(R0[k]), vs_rk=rule(k, "rk"), vs_skA3=rule(k, "skarchive_A3") if "skarchive_A3" in P else "")
    res[task] = out
json.dump(res, open(f"{OUT}/scores.json", "w"), indent=1)
for task, o in res.items():
    print(f"\n===== {task}: Part S (same region; kriging ref = better of day-only RK and archive SK on validation)")
    for a, s in o["S"].items():
        print(f"  {a}: kriging ref {s['kriging_ref']}, global linear ref {s['global_linear_ref']}")
        for k, r in sorted(s["rows"].items(), key=lambda kv: kv[1]["rmse"]):
            print(f"    {k:22s} RMSE {r['rmse']:.3f}  vs kriging {r['vs_kriging']}" + (f";  vs global linear {r['vs_global_linear']}" if r["vs_global_linear"] else ""))
    print(f"  Part Z (zero-shot; ref = day-only RK; second column vs archive SK with the local 3-year archive)")
    for k, r in sorted(o["Z"].items(), key=lambda kv: kv[1]["rmse"]):
        print(f"    {k:26s} RMSE {r['rmse']:.3f}  vs RK {r['vs_rk']};  vs SK A3 {r['vs_skA3']}")

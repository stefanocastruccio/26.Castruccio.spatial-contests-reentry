"""DESIGN.md section 5: RMSE, fair CRPS and Brier (10, 25 mm) on the 196 test days with the block bootstrap of
../full_test (10 k-means blocks per day, 10,000 resamples, seed 0) and the references of section 3 (validation only).
SUBSET=orig24 restricts to the 24 test days of the earlier tests (information only).
the per-day k-means block labels are stored in out/blocks_ext_<task>.npz (day index, withheld land-cell indices,
labels; all 196 days) and read from there when present; written once with the same KMeans call when missing."""
import json, os, numpy as np
from sklearn.cluster import KMeans
from common_ext import setup, masks, OUT, TASKS, FULL_OUT, SPARSE_OUT0
from probscore_lib import crps
from crps_qs import crps_for
# (post hoc): CRPS=qs -> the methods whose 32 members are QUANTILES at (k - 0.5)/32 (all except
# diffusion_* and cgsk_*, which are samples) are scored by the quantile-score approximation of crps_qs.py, the log-SK
# validation CRPS used for the CRPS reference is taken from out/logsk_val_qs_<ARCH>.json (same members, same validation
# days), and the outputs get the suffix _qs. Brier unchanged. Default (CRPS unset): the original scores, unchanged.
QS = os.environ.get("CRPS") in ("qs", "exact")
# (post hoc check): CRPS=exact -> as CRPS=qs, but rk, rkb_*, skarchive_* and logsk_* get the exact CRPS of their
# censored (log-)Gaussian predictive distribution (crps_qs.crps_exact) and the log-SK validation CRPS is the exact one;
# outputs get the suffix _exact.
EXACT = os.environ.get("CRPS") == "exact"
from common_scale import pick_days

D, tr, vd, td, cells = setup(); XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]
sel = np.arange(len(td))
if os.environ.get("SUBSET") == "orig24": sel = np.flatnonzero(np.isin(td, pick_days(D, 2021))); assert len(sel) == 24
ARCH = ("A3", "A10", "A30"); DIFF = ("A3", "A10", "A30", "A30_nosk", "carpathians_nosk", "pyrenees_nosk")
names = ["rk", "tabicl"] + [f"{k}_{a}" for a in ARCH for k in ("skarchive", "eof", "cgsk", "logsk", "tabicl_arch", "tabicl_archsk")] \
    + [f"diffusion_{t}" for t in DIFF] + ["rkb_carpathians", "rkb_pyrenees"]
J = lambda f: json.load(open(f))


def blocks(task):
    """Per test day (all of td): k-means labels of the withheld land cells (indices into `cells`), cached in OUT."""
    f = f"{OUT}/blocks_ext_{task}.npz"; idx = [np.flatnonzero(masks(D, d, task).ravel()[cells]) for d in td]
    if os.path.exists(f):
        z = np.load(f); o = z["offsets"]; assert np.array_equal(z["day_index"], td), f
        assert all(np.array_equal(z["cell"][o[i]:o[i + 1]], idx[i]) for i in range(len(td))), f
        return [z["label"][o[i]:o[i + 1]] for i in range(len(td))]
    lab = [KMeans(10, n_init=4, random_state=0).fit_predict(XY[j]) for j in idx]
    np.savez_compressed(f, day_index=td, offsets=np.r_[0, np.cumsum([len(j) for j in idx])], cell=np.concatenate(idx),
                        label=np.concatenate(lab).astype(np.int8))
    return lab


res = {}; lines = []
for task in TASKS:
    y = [np.asarray(a, float) for a in np.load(f"{OUT}/truth_{task}.npy", allow_pickle=True)]; y = [y[i] for i in sel]
    def ld(kind, k):
        f = f"{OUT}/{kind}_{k}_{task}.npy"
        if not os.path.exists(f): return None
        a = np.load(f, allow_pickle=True); return [np.asarray(a[i], float) for i in sel]
    groups = []; LAB = blocks(task)
    for i, s_ in enumerate(sel):
        lab = LAB[s_]
        groups += [(i, np.flatnonzero(lab == g)) for g in range(10)]
    cnt = np.array([len(j) for _, j in groups]); B = np.random.default_rng(0).integers(0, len(groups), (10_000, len(groups)))
    S = {}
    for k in names:
        P, M = ld("pred", k), ld("members", k); S[k] = {}
        if P is not None: S[k]["SSE"] = np.array([((P[i][j] - y[i][j]) ** 2).sum() for i, j in groups])
        if M is not None:
            M = [np.sort(x, 1) for x in M]; c_ = [crps_for(k, M[i], y[i], QS, EXACT) for i in range(len(y))]
            S[k]["CRPS"] = np.array([c_[i][j].sum() for i, j in groups])
            for t in (10, 25):
                b = [((M[i] > t).mean(1) - (y[i] > t)) ** 2 for i in range(len(y))]; S[k][f"Brier>{t}"] = np.array([b[i][j].sum() for i, j in groups])
    tr_ = {"SSE": lambda v: np.sqrt(v)}; f_ = lambda s: tr_.get(s, lambda v: v)

    def cmp(k, r, s):
        if s not in S.get(k, {}) or s not in S.get(r, {}): return None
        v, w = S[k][s], S[r][s]; m0, r0 = f_(s)(v.sum() / cnt.sum()), f_(s)(w.sum() / cnt.sum())
        if k == r: return dict(score=float(m0), txt="reference")
        lo, hi = np.percentile(f_(s)(v[B].sum(1) / cnt[B].sum(1)) / r0, [2.5, 97.5])
        return dict(score=float(m0), txt=f"{m0 / r0:.3f} [{lo:.3f}, {hi:.3f}] " + ("beats ref" if hi < 1 else "ref better" if lo > 1 else "not separated"))
    rkv = J(f"{SPARSE_OUT0}/rk_val_{task}.json")[f"val_{task}"]["rmse"]; out = {}
    for a in ARCH:
        ch = J(f"{FULL_OUT}/archive_choices_{a}.json")[task]; cg = J(f"{OUT}/cgsk_choices_{a}.json")[task] if os.path.exists(f"{OUT}/cgsk_choices_{a}.json") else None
        lg = J(f"{FULL_OUT}/logsk_choices_{a}.json")[task]
        cand = {"rk": rkv, f"skarchive_{a}": ch["sk_val_rmse"]}; cc = {f"logsk_{a}": (J(f"{OUT}/logsk_val_qs_{a}.json")[task]["val_crps_exact" if EXACT else "val_crps_qs"] if QS else lg["val_crps"])[str(lg["shrink"])]}
        if cg: cand[f"cgsk_{a}"] = cg["val_rmse"]; cc[f"cgsk_{a}"] = cg["val_crps"]
        ref = min(cand, key=cand.get); pref = min(cc, key=cc.get)
        ref2 = f"skarchive_{a}" if ch["sk_val_rmse"] <= ch["eof_val_rmse"] else f"eof_{a}"
        rows = ["rk", f"skarchive_{a}", f"eof_{a}", f"cgsk_{a}", f"logsk_{a}", f"tabicl_arch_{a}", f"tabicl_archsk_{a}", f"diffusion_{a}"]
        out[a] = dict(rmse_ref=ref, rmse_ref_val=cand, global_linear_ref=ref2, prob_ref=pref, prob_ref_val=cc,
                      RMSE={k: cmp(k, ref, "SSE") for k in rows}, RMSE_vs_global_linear={k: cmp(k, ref2, "SSE") for k in rows if k.startswith(("tabicl", "diffusion"))},
                      **{s: {k: cmp(k, pref, s) for k in rows} for s in ("CRPS", "Brier>10", "Brier>25")})
    zr = ["rk", "rkb_carpathians", "rkb_pyrenees", "tabicl", "diffusion_carpathians_nosk", "diffusion_pyrenees_nosk", "diffusion_A30_nosk",
          "skarchive_A3", "logsk_A3", "cgsk_A3"]
    out["Z"] = {s: {k: cmp(k, "rk", s2) for k in zr} for s, s2 in (("RMSE", "SSE"), ("CRPS", "CRPS"), ("Brier>10", "Brier>10"), ("Brier>25", "Brier>25"))}
    res[task] = out
    lines.append(f"\n===== {task}: {len(sel)} test days, {len(groups)} blocks")
    for a in ARCH:
        o = out[a]; lines.append(f"  {a}: RMSE ref {o['rmse_ref']} (validation RMSE {', '.join(f'{k} {v:.3f}' for k, v in o['rmse_ref_val'].items())}); "
                                 f"CRPS ref {o['prob_ref']} (validation CRPS {', '.join(f'{k} {v:.4f}' for k, v in o['prob_ref_val'].items())})")
        for s in ("RMSE", "CRPS", "Brier>10", "Brier>25"):
            lines.append(f"    {s}")
            for k, r in sorted(((k, r) for k, r in o[s].items() if r), key=lambda kv: kv[1]["score"]):
                g = o["RMSE_vs_global_linear"].get(k) if s == "RMSE" else None
                lines.append(f"      {k:22s} {r['score']:.4f}  {r['txt']}" + (f";  vs global linear {g['txt']}" if g else ""))
    lines.append("  Part Z (reference day-only RK)")
    for s, rows in out["Z"].items():
        lines.append(f"    {s}")
        for k, r in sorted(((k, r) for k, r in rows.items() if r), key=lambda kv: kv[1]["score"]): lines.append(f"      {k:26s} {r['score']:.4f}  {r['txt']}")
suf = ("_orig24" if len(sel) == 24 else "") + ("_exact" if EXACT else "_qs" if QS else "")
json.dump(res, open(f"{OUT}/scores_ext{suf}.json", "w"), indent=1); open(f"{OUT}/scores_ext{suf}.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

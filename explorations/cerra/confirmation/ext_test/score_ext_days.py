"""POST HOC (added after the results, see DESIGN.md "Post-hoc sensitivity"). Rescoring of the
stored ext_test predictions only; nothing is refitted and no choice depends on it.
For every method / task / archive / metric that score_ext.py compares, with the same references (validation choices of
score_ext.py) and the same zero-shot section:
  (a) PAIRED block bootstrap: the 1,960 pooled k-means blocks of score_ext.py (out/blocks_ext_<task>.npz), 10,000 resamples
      (seed 0, the same draws as score_ext.py); ratio = method score / reference score on the SAME resample.
  (b) DAY-LEVEL PAIRED bootstrap: the 196 test days resampled with replacement (10,000 resamples, seed 0); ratio = method
      score / reference score on the same resample (a day enters with all its withheld cells).
Scores as in score_ext.py: RMSE = sqrt(pooled SSE / cells), CRPS and Brier = pooled mean. Verdict: "beats ref" if hi < 1,
"ref better" if lo > 1, else "not separated". Output out/scores_ext_days.json (structure of scores_ext.json; each entry
score, ratio, paired, days) and out/scores_ext_days.txt.
Diagnostics (sparse2, diffusion_A10 and skarchive_A10) -> out/posthoc_diag.json:
  block width = 2 x RMS distance (km) of a block's cells from its centroid, median over the 1,960 blocks;
  within-day error correlogram: per day a 3,000-cell subsample of the withheld cells (seed = day index), all pairs within the
  day, 40 equal distance bins up to 2 x the median block width, pooled over days; correlation per bin computed (i) on raw
  errors with the pooled mean and variance and (ii) on errors standardised within each day (day mean and sd); reported:
  the first bin (centre, km) where the correlation is below 0.1;
  lag-1 autocorrelation of the daily mean error over the 196 test days in date order (all consecutive test days, and only
  calendar-adjacent pairs)."""
import json, os, numpy as np
from common_ext import setup, OUT, TASKS, FULL_OUT, SPARSE_OUT0
from probscore_lib import crps
from crps_qs import crps_for
# (post hoc): CRPS=qs -> the methods whose 32 members are QUANTILES at (k - 0.5)/32 (all except
# diffusion_* and cgsk_*, which are samples) are scored by the quantile-score approximation of crps_qs.py, the log-SK
# validation CRPS used for the CRPS reference is taken from out/logsk_val_qs_<ARCH>.json (same members, same validation
# days), and the outputs get the suffix _qs. Brier unchanged. Default (CRPS unset): the original scores, unchanged.
QS = os.environ.get("CRPS") == "qs"

D, tr, vd, td, cells = setup(); XY = np.c_[D["xkm"].ravel()[cells], D["ykm"].ravel()[cells]]
ARCH = ("A3", "A10", "A30"); DIFF = ("A3", "A10", "A30", "A30_nosk", "carpathians_nosk", "pyrenees_nosk")
names = ["rk", "tabicl"] + [f"{k}_{a}" for a in ARCH for k in ("skarchive", "eof", "cgsk", "logsk", "tabicl_arch", "tabicl_archsk")] \
    + [f"diffusion_{t}" for t in DIFF] + ["rkb_carpathians", "rkb_pyrenees"]
J = lambda f: json.load(open(f)); NB = 10_000
f_ = lambda s: np.sqrt if s == "SSE" else (lambda v: v)
verdict = lambda lo, hi: "beats ref" if hi < 1 else "ref better" if lo > 1 else "not separated"
res = {}; lines = []; diag = {}
for task in TASKS:
    y = [np.asarray(a, float) for a in np.load(f"{OUT}/truth_{task}.npy", allow_pickle=True)]
    z = np.load(f"{OUT}/blocks_ext_{task}.npz"); o = z["offsets"]; assert np.array_equal(z["day_index"], td)
    LAB = [z["label"][o[i]:o[i + 1]] for i in range(len(td))]
    groups = [(i, np.flatnonzero(LAB[i] == g)) for i in range(len(td)) for g in range(10)]
    gday = np.array([i for i, _ in groups]); cnt = np.array([len(j) for _, j in groups]); nd = len(td)
    cday = np.bincount(gday, cnt, nd)
    B = np.random.default_rng(0).integers(0, len(groups), (NB, len(groups)))   # same draws as score_ext.py
    BD = np.random.default_rng(0).integers(0, nd, (NB, nd))
    S = {}
    for k in names:
        fp, fm = f"{OUT}/pred_{k}_{task}.npy", f"{OUT}/members_{k}_{task}.npy"; S[k] = {}
        if os.path.exists(fp):
            P = np.load(fp, allow_pickle=True); S[k]["SSE"] = np.array([((np.asarray(P[i], float)[j] - y[i][j]) ** 2).sum() for i, j in groups]); del P
        if os.path.exists(fm):
            M = [np.sort(np.asarray(x, float), 1) for x in np.load(fm, allow_pickle=True)]; c_ = [crps_for(k, M[i], y[i], QS) for i in range(nd)]
            S[k]["CRPS"] = np.array([c_[i][j].sum() for i, j in groups])
            for t in (10, 25):
                b = [((M[i] > t).mean(1) - (y[i] > t)) ** 2 for i in range(nd)]; S[k][f"Brier>{t}"] = np.array([b[i][j].sum() for i, j in groups])
            del M, c_

    def cmp(k, r, s):
        if s not in S.get(k, {}) or s not in S.get(r, {}): return None
        v, w = S[k][s], S[r][s]; F = f_(s); m0, r0 = F(v.sum() / cnt.sum()), F(w.sum() / cnt.sum())
        if k == r: return dict(score=float(m0), paired="reference", days="reference")
        out = dict(score=float(m0), ratio=float(m0 / r0))
        vb, wb, cb = v[B].sum(1), w[B].sum(1), cnt[B].sum(1)
        lo, hi = np.percentile(F(vb / cb) / F(wb / cb), [2.5, 97.5]); out["paired"] = f"{m0 / r0:.3f} [{lo:.3f}, {hi:.3f}] {verdict(lo, hi)}"
        vdy, wdy = np.bincount(gday, v, nd), np.bincount(gday, w, nd); cd = cday[BD].sum(1)
        lo, hi = np.percentile(F(vdy[BD].sum(1) / cd) / F(wdy[BD].sum(1) / cd), [2.5, 97.5]); out["days"] = f"{m0 / r0:.3f} [{lo:.3f}, {hi:.3f}] {verdict(lo, hi)}"
        return out
    rkv = J(f"{SPARSE_OUT0}/rk_val_{task}.json")[f"val_{task}"]["rmse"]; out = {}
    for a in ARCH:   # references exactly as score_ext.py (validation only)
        ch = J(f"{FULL_OUT}/archive_choices_{a}.json")[task]; cg = J(f"{OUT}/cgsk_choices_{a}.json")[task] if os.path.exists(f"{OUT}/cgsk_choices_{a}.json") else None
        lg = J(f"{FULL_OUT}/logsk_choices_{a}.json")[task]
        cand = {"rk": rkv, f"skarchive_{a}": ch["sk_val_rmse"]}; cc = {f"logsk_{a}": (J(f"{OUT}/logsk_val_qs_{a}.json")[task]["val_crps_qs"] if QS else lg["val_crps"])[str(lg["shrink"])]}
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
    lines.append(f"\n===== {task}: {nd} test days, {len(groups)} blocks   [paired = block bootstrap, same resample | days = day-level paired bootstrap]")
    for a in ARCH:
        oa = out[a]; lines.append(f"  {a}: RMSE ref {oa['rmse_ref']}; CRPS ref {oa['prob_ref']}")
        for s in ("RMSE", "CRPS", "Brier>10", "Brier>25"):
            lines.append(f"    {s}")
            for k, r in sorted(((k, r) for k, r in oa[s].items() if r), key=lambda kv: kv[1]["score"]):
                g = oa["RMSE_vs_global_linear"].get(k) if s == "RMSE" else None
                lines.append(f"      {k:22s} {r['score']:.4f}  paired {r['paired']:34s} days {r['days']}"
                             + (f";  vs global linear: paired {g['paired']}, days {g['days']}" if g else ""))
    lines.append("  Part Z (reference day-only RK)")
    for s, rows in out["Z"].items():
        lines.append(f"    {s}")
        for k, r in sorted(((k, r) for k, r in rows.items() if r), key=lambda kv: kv[1]["score"]):
            lines.append(f"      {k:26s} {r['score']:.4f}  paired {r['paired']:34s} days {r['days']}")

    if task == "sparse2" and not QS:   # diagnostics (not repeated under CRPS=qs: they do not involve the CRPS)
        idx = [z["cell"][o[i]:o[i + 1]] for i in range(nd)]
        wid = np.array([2 * np.sqrt((((XY[idx[i][j]] - XY[idx[i][j]].mean(0)) ** 2).sum(1)).mean()) for i, j in groups])
        W = float(np.median(wid)); edges = np.linspace(0, 2 * W, 41); ctr = (edges[:-1] + edges[1:]) / 2
        dates = np.array([np.datetime64(D["dates"][d]) for d in td]); assert (np.diff(dates) > np.timedelta64(0, "D")).all()
        adj = np.diff(dates) == np.timedelta64(1, "D")
        diag = dict(block_width_km=dict(median=W, q25=float(np.percentile(wid, 25)), q75=float(np.percentile(wid, 75))),
                    bins_km=ctr.tolist(), methods={})
        for k in ("diffusion_A10", "skarchive_A10"):
            P = np.load(f"{OUT}/pred_{k}_{task}.npy", allow_pickle=True); e = [np.asarray(P[i], float) - y[i] for i in range(nd)]; del P
            em = np.concatenate(e); mu, var = em.mean(), em.var()
            n = np.zeros(40); sr = np.zeros(40); ss = np.zeros(40)
            for i in range(nd):
                rs = np.random.default_rng(int(td[i])); sub = rs.choice(len(e[i]), min(3000, len(e[i])), replace=False)
                x = XY[idx[i][sub]]; ei = e[i][sub]; zi = (ei - ei.mean()) / ei.std()
                iu = np.triu_indices(len(sub), 1); h = np.sqrt(((x[iu[0]] - x[iu[1]]) ** 2).sum(1)); b = np.digitize(h, edges) - 1; ok = b < 40
                b = b[ok]; a0, a1 = iu[0][ok], iu[1][ok]
                n += np.bincount(b, minlength=40); sr += np.bincount(b, (ei[a0] - mu) * (ei[a1] - mu), 40); ss += np.bincount(b, zi[a0] * zi[a1], 40)
            cr, cs = sr / n / var, ss / n
            first = lambda c: float(ctr[np.flatnonzero(c < 0.1)[0]]) if (c < 0.1).any() else None
            dm = np.array([x.mean() for x in e])
            diag["methods"][k] = dict(corr_raw=cr.tolist(), corr_daystd=cs.tolist(), pairs=n.astype(int).tolist(),
                                      below_0_1_raw_km=first(cr), below_0_1_daystd_km=first(cs),
                                      lag1_daily_mean_error_all=float(np.corrcoef(dm[:-1], dm[1:])[0, 1]),
                                      lag1_daily_mean_error_calendar_adjacent=float(np.corrcoef(dm[:-1][adj], dm[1:][adj])[0, 1]),
                                      n_calendar_adjacent_pairs=int(adj.sum()))
suf = "_qs" if QS else ""
json.dump(res, open(f"{OUT}/scores_ext_days{suf}.json", "w"), indent=1); open(f"{OUT}/scores_ext_days{suf}.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
if not QS: json.dump(diag, open(f"{OUT}/posthoc_diag.json", "w"), indent=1); print(json.dumps({k: v for k, v in diag.items() if k != "bins_km"} | {"methods": {
    k: {kk: vv for kk, vv in v.items() if not kk.startswith(("corr", "pairs"))} for k, v in diag["methods"].items()}}, indent=1))

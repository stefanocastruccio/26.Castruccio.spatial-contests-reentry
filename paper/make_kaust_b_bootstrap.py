"""Block-bootstrap intervals for the eight KAUST2 1b/3b keys (Supporting Information), following make_bootstrap.py:
50 k-means blocks of the test coordinates (KMeans(50, n_init=3, random_state=0)), 10,000 resamples of whole blocks,
marginal 95% interval of (our RMSE on the resample) / (published winner's RMSE) - 1 (%), paired interval of other-family vs
best kriging/GP on the same resamples, Monte Carlo SE of each limit from ten batches of 1,000 (mcse as in make_bootstrap.py).
Fresh np.random.default_rng(0) per key. Entries from results2/<key>/metrics.csv (holdout, Bayesian excluded, NaN rows excluded).
Needs the per-location predictions of the default runs, which are not in the repository or the release;
the output is stored as paper/tables/kaust_b_bootstrap.csv. The blocks go through bootblocks_io.py like the other
bootstrap scripts and are stored in tables/blocks/ (kaust1b*_k50.npz, kaust3b*_k50.npz; written on the cluster, where the
predictions are).
usage: python make_kaust_b_bootstrap.py <repository root> <results_dir> <data/kaust> <out.csv>"""
import os, sys
import numpy as np, pandas as pd
CODE, R, LB, OUT = sys.argv[1:5]
sys.path.insert(0, CODE); os.chdir(CODE)
import models as Mod
import bootblocks_io
NB, NBLK, NBATCH = 10000, 50, 10


def mcse(x, q):
    b = np.array([np.percentile(c, q) for c in np.array_split(x, NBATCH)])
    return float(b.std(ddof=1) / np.sqrt(NBATCH))


l1b, l3b = (pd.read_csv(os.path.join(LB, f"leaderboard_{k}.csv")) for k in ("1b", "3b"))
KEYS = [("kaust1b1", l1b["1b1"].min()), ("kaust1b2", l1b["1b2"].min())] + \
       [(f"kaust3b{k}z{v}f", l3b[f"3b{k}z{v}"].min()) for k in (1, 2, 3) for v in (1, 2)]
cls = {c.name: c.__name__ for c in Mod.ALL_MODELS}
rows = []
for ds, win in KEYS:
    rng = np.random.default_rng(0)
    Mod.set_dataset(ds); d, _ = Mod.load(ds)
    M = pd.read_csv(os.path.join(R, ds, "metrics.csv"))
    M = M[(M.scheme == "holdout") & ~M.model.str.startswith("Bayesian") & M.RMSE_mean.notna()].copy()
    M["fam"] = M.model.map(Mod.FAMILY_BY_NAME); col = "RMSE_mean"
    best = M.sort_values(col).iloc[0]
    kr = M[M.fam == "Kriging & GPs"].sort_values(col).iloc[0]
    mo = M[~M.fam.isin(["Kriging & GPs", "Baselines"])].sort_values(col).iloc[0]
    m2 = M[~M.fam.isin(["Kriging & GPs", "Baselines"]) & ~M.model.str.startswith("NN-GLS")].sort_values(col).iloc[0]
    ent = [("kgp", kr), ("other", mo), ("other_excl_nngls", m2), ("best", best)]
    P = [pd.read_csv(os.path.join(R, ds, "cache", f"{cls[r.model]}__holdout_0_0.csv"), usecols=["idx", "obs", "pred"]).sort_values("idx").reset_index(drop=True) for _, r in ent]
    for p in P[1:]:
        assert (P[0].idx.values == p.idx.values).all() and np.isfinite(p.pred).all()
    xy = d.loc[P[0].idx, ["x", "y"]].to_numpy()
    blocks = bootblocks_io.blocks(ds, P[0].idx.values, xy, NBLK)  # stored in tables/blocks/ on first run
    errs = [(p.obs - p.pred).to_numpy() for p in P]
    ub = np.unique(blocks); idx = [np.flatnonzero(blocks == b) for b in ub]
    S = np.empty((NB, len(errs)))
    for i in range(NB):
        pick = np.concatenate([idx[j] for j in rng.integers(0, len(ub), len(ub))])
        for k, e in enumerate(errs):
            S[i, k] = np.sqrt((e[pick] ** 2).mean())
    pts = [np.sqrt((e ** 2).mean()) for e in errs]
    for k, (role, r) in enumerate(ent):
        x = 100 * (S[:, k] / win - 1); lo, hi = np.percentile(x, [2.5, 97.5])
        row = dict(key=ds, role=role, model=r.model, family=r.fam, rmse=pts[k], winner_rmse=win, rel_pct=100 * (pts[k] / win - 1),
                   lo_pct=lo, hi_pct=hi, mcse_lo=mcse(x, 2.5), mcse_hi=mcse(x, 97.5))
        if role in ("other", "other_excl_nngls"):
            y = 100 * (S[:, k] / S[:, 0] - 1); plo, phi = np.percentile(y, [2.5, 97.5])
            row.update(paired_vs_kgp_pct=100 * (pts[k] / pts[0] - 1), paired_lo_pct=plo, paired_hi_pct=phi,
                       paired_mcse_lo=mcse(y, 2.5), paired_mcse_hi=mcse(y, 97.5))
        rows.append(row)
    print(ds, "done", flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.6g")

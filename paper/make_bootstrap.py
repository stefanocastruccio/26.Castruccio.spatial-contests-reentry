"""Sampling uncertainty of the 2026 scores on each leaderboard: spatial block bootstrap over the test locations
(50 k-means blocks of the test coordinates, 10,000 resamples) of the score of the best kriging/GP entry and of the best
entry of any other family (baselines excluded), expressed relative to the original winner's published score. The winner's
own sampling variability cannot be computed (its predictions are not public), so the marginal intervals describe the sampling
variability of our score against a fixed published number (not a bound); paired intervals between our own entries show how
much sharper a paired comparison would be. Usage: python3 make_bootstrap.py [RESULTS_DIR]. Writes tables/bootstrap_rows.csv (drawn as Supporting Information
Figure S5 by make_leaderboard_fig.py), bootstrap_caption.tex, bootstrap_extra.csv, bootstrap_mcse.csv and bootstrap_99.csv (99% limits)."""
from fmtpct import rel as _relpct, pct as _pct
import os, sys
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "data")
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "..", "results2")
from predictions_check import require; require(R, "make_bootstrap.py")
sys.path.insert(0, os.path.join(H, "..")); sys.path.insert(0, H)
import models as Mod
from make_tables_data import HEATON

from make_bootstrap_boards import B
import bootblocks_io
NB, NBLK, rng = 10000, 50, np.random.default_rng(0)
L99 = []  # marginal 99% limits of the two entries of each row (tables/bootstrap_99.csv)
NBATCH = 10  # Monte Carlo error of the interval limits: spread of the limits over NBATCH batches of NB/NBATCH resamples


def mcse(x, q):
    """Monte Carlo standard error (percentage points) of the q-th percentile of the bootstrap draws x (already in %)."""
    b = np.array([np.percentile(c, q) for c in np.array_split(x, NBATCH)])
    return float(b.std(ddof=1) / np.sqrt(NBATCH))


MCSE = []
EXTRA = {"heaton": ["TabICL", "RegressionKriging"]}  # MODIS: quoted in the main text (Section 4.1) with an interval: TabICL next to KED and GCN-L; regression kriging, the one-team submission
EXT = []
EXTRA_MAE = {"heaton": (["GCNLabel", "TabICL", "UniversalKriging"], 1.10)}  # MODIS MAE against the SPDE approach's published 1.10 (Section 4.1)


def scores(errs, blocks, mae, extra_mae=()):
    """Bootstrap distributions of the scores of several entries on the SAME resamples of blocks (paired). The columns
    after the errs ones are the MAE of the entries in extra_mae, on the same resamples (no extra random draws)."""
    ub = np.unique(blocks); idx = [np.flatnonzero(blocks == b) for b in ub]
    out = np.empty((NB, len(errs) + len(extra_mae)))
    for i in range(NB):
        pick = np.concatenate([idx[j] for j in rng.integers(0, len(ub), len(ub))])
        for k, err in enumerate(errs):
            e = err[pick]; out[i, k] = np.abs(e).mean() if mae else np.sqrt((e ** 2).mean())
        for k, err in enumerate(extra_mae):
            out[i, len(errs) + k] = np.abs(err[pick]).mean()
    return out


def fp(v):
    return f"{v:+.2f}" if abs(v) < 0.1 else f"{v:+.1f}"


# One random stream for all boards: compute the boards of the first full run (G3, G8, G11, G16 of KAUST1 1b) in their
# original order and the 1b fields added later after them, so that adding a field never changes the draws of the others;
# rows are written in display order (B).
FIRST_1B = {"kaust21g03", "kaust21g08", "kaust21g11", "kaust21g16"}
ADDED_1B = ["kaust21g01", "kaust21g05", "kaust21g07", "kaust21g10", "kaust21g06", "kaust21g12",
            "kaust21g02", "kaust21g04", "kaust21g09", "kaust21g13", "kaust21g14", "kaust21g15"]  # in the order they were added; append new fields at the end
ORDER = [b for b in B if not b[1].startswith("kaust21g") or b[1] in FIRST_1B] + sorted([b for b in B if b[1].startswith("kaust21g") and b[1] not in FIRST_1B], key=lambda b: ADDED_1B.index(b[1]))
rows = []
for lab, ds, met, win in ORDER:
    Mod.set_dataset(ds); d, _ = Mod.load(ds)
    M = pd.read_csv(os.path.join(R, ds, "metrics.csv")); M = M[(M.scheme == "holdout") & ~M.model.str.startswith("Bayesian")]
    M["fam"] = M.model.map(Mod.FAMILY_BY_NAME); col = "MAE_mean" if met == "mae" else "RMSE_mean"
    kr = M[M.fam == "Kriging & GPs"].sort_values(col).iloc[0]
    mo = M[~M.fam.isin(["Kriging & GPs", "Baselines"])].sort_values(col).iloc[0]
    m2 = M[~M.fam.isin(["Kriging & GPs", "Baselines"]) & ~M.model.str.startswith("NN-GLS")].sort_values(col).iloc[0]
    cls = {c.name: c.__name__ for c in Mod.ALL_MODELS}
    out = [lab]
    P = [pd.read_csv(os.path.join(R, ds, "cache", f"{cls[r.model]}__holdout_0_0.csv"), usecols=["idx", "obs", "pred"]).sort_values("idx").reset_index(drop=True) for r in (kr, mo, m2)]
    ext = [n for n in EXTRA.get(ds, [])]  # further entries quoted with an interval in the text, on the same resamples
    P += [pd.read_csv(os.path.join(R, ds, "cache", f"{n}__holdout_0_0.csv"), usecols=["idx", "obs", "pred"]).sort_values("idx").reset_index(drop=True) for n in ext]
    assert (P[0].idx.values == P[1].idx.values).all()
    xy = d.loc[P[0].idx, ["x", "y"]].to_numpy()
    blocks = bootblocks_io.blocks(ds, P[0].idx.values, xy, NBLK)
    errs = [(p.obs - p.pred).to_numpy() for p in P]
    xm, xw = EXTRA_MAE.get(ds, ([], None))
    xe = [(lambda q: (q.obs - q.pred).to_numpy())(pd.read_csv(os.path.join(R, ds, "cache", f"{n}__holdout_0_0.csv"), usecols=["idx", "obs", "pred"]).sort_values("idx").reset_index(drop=True)) for n in xm]
    S = scores(errs, blocks, met == "mae", xe)
    for j, (n, e) in enumerate(zip(xm, xe)):
        lo, hi = np.percentile(S[:, len(errs) + j] / xw, [2.5, 97.5])
        EXT.append((lab + " (MAE)", Mod.DISPLAY[n][0], round(100 * (np.abs(e).mean() / xw - 1), 2), round(100 * (lo - 1), 2), round(100 * (hi - 1), 2)))
    pts = [np.abs(e).mean() if met == "mae" else np.sqrt((e ** 2).mean()) for e in errs]
    for j, n in enumerate(ext):
        lo, hi = np.percentile(S[:, 3 + j] / win, [2.5, 97.5])
        EXT.append((lab, Mod.DISPLAY[n][0], round(100 * (pts[3 + j] / win - 1), 2), round(100 * (lo - 1), 2), round(100 * (hi - 1), 2)))
    for k, r in enumerate((kr, mo)):
        lo, hi = np.percentile(S[:, k] / win, [2.5, 97.5])
        L99.append((lab, Mod.SHORT_BY_NAME[r.model], *(round(100 * (v - 1), 3) for v in np.percentile(S[:, k] / win, [0.5, 99.5]))))
        MCSE.append((lab, "marginal", r.model, mcse(100 * (S[:, k] / win - 1), 2.5), mcse(100 * (S[:, k] / win - 1), 97.5)))
        out += [Mod.SHORT_BY_NAME[r.model].replace("&", r"\&"), f"{100 * (pts[k] / win - 1):+.6f}", f"[{100 * (lo - 1):+.1f}, {100 * (hi - 1):+.1f}]"]
        if k == 0: HW = 100 * (hi - lo) / 2  # half-width of the marginal interval of the best kriging/GP entry
    for k in (1, 2):
        dlo, dhi = np.percentile(100 * (S[:, k] / S[:, 0] - 1), [2.5, 97.5])
        MCSE.append((lab, "paired", (mo if k == 1 else m2).model, mcse(100 * (S[:, k] / S[:, 0] - 1), 2.5), mcse(100 * (S[:, k] / S[:, 0] - 1), 97.5)))
        if k == 2:
            out += [Mod.SHORT_BY_NAME[m2.model].replace("&", r"\&") if m2.model != mo.model else "(same)"]
        out += [f"{100 * (pts[k] / pts[0] - 1):+.6f}", f"[{fp(dlo)}, {fp(dhi)}]"]
    out.append(f"{HW:.1f}")
    rows.append(out); print(out)
rows = [rows[ORDER.index(b)] for b in B]
from fmtpct import board_order
rows = sorted(rows, key=lambda r: board_order(r[0]))  # display in the order of Figure S2
CAP = (r"Sampling uncertainty of the 2026 scores, from a spatial block bootstrap of the test locations (50 $k$-means blocks, 10{,}000 resamples; Monte Carlo standard error of every interval limit at most " + f"{max(max(a, b) for *_, a, b in MCSE):.1f}" + r" percentage points, from ten batches of 1{,}000 resamples). Left: score of the best kriging or Gaussian process entry and of the best entry of any other family (baselines excluded), in the color and marker of its family, relative to the original winner's published score, with marginal 95\% intervals; they describe the sampling variability of our score against a fixed published number; a paired comparison with the winner, which would need its predictions, would likely be sharper, as the paired differences show. Right: paired difference of the best other entry relative to the best kriging or Gaussian process entry, computed on the same resamples; filled: its 95\% interval excludes zero. The two entries are named on the right. Both axes use a symmetric logarithmic scale, linear within $\pm1\%$. The values, the paired intervals for the best other entry excluding NN-GLS (a hybrid that kriges its network residuals) and the half-width of the marginal interval of the best kriging or Gaussian process entry are in \texttt{paper/tables/bootstrap\_rows.csv} in the repository. The intervals keep each fitted entry fixed; they do not include the variability from refitting it. Blocks are not fully independent, in particular on MODIS, whose test pixels form a few large gaps. On MODIS the paired interval of GCN-L against KED, filled here, excludes zero with 50 blocks but not with 25, so we call it borderline (Section~\ref{sec:boot}). ").rstrip()
# every column, including those not printed (paired difference excluding NN-GLS, detectable margin): read by verify_claims.py
pd.DataFrame(rows, columns=["leaderboard", "kgp", "kgp_rel", "kgp_ci", "other", "other_rel", "other_ci", "paired", "paired_ci",
                            "ex_model", "ex_paired", "ex_ci", "detectable"]).to_csv(os.path.join(H, "tables", "bootstrap_rows.csv"), index=False)
open(os.path.join(H, "tables", "bootstrap_caption.tex"), "w").write(CAP + "%\n")  # caption of Figure S5
pd.DataFrame(L99, columns=["leaderboard", "model", "lo99", "hi99"]).to_csv(os.path.join(H, "tables", "bootstrap_99.csv"), index=False)
pd.DataFrame(EXT, columns=["leaderboard", "model", "vs_winner", "lo", "hi"]).to_csv(os.path.join(H, "tables", "bootstrap_extra.csv"), index=False)
pd.DataFrame(MCSE, columns=["leaderboard", "interval", "model", "mcse_lo", "mcse_hi"]).to_csv(os.path.join(H, "tables", "bootstrap_mcse.csv"), index=False)

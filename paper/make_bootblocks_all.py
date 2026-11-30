"""Sensitivity of the block bootstrap to the number of k-means blocks on every leaderboard (Supporting Information Table
S4). For our best entry on each leaderboard (the lower test score of the best kriging/GP entry and of the best entry of
any other family, as in make_bootstrap.py), the marginal 95% percentile interval of its score relative to the original
winner's published score, with 25, 50 and 100 blocks of the test locations (100,000 resamples each, drawn independently
of those of Figure S5, so the 50-block column differs from it by Monte Carlo error; Monte Carlo standard error of every
limit from ten batches, in the CSV). It also compares the size of the
50 blocks with the distance over which the errors of that entry are correlated: block width = median over blocks of twice
the root-mean-square distance of its locations from the block centroid; correlation length = the smallest distance at
which the empirical correlogram of the errors (pairs of up to 3,000 test locations, 40 bins of equal width up to twice
the block width; correlation = mean product of the centred errors of the pairs in a bin divided by their variance) falls
below 0.1; when that happens within the first two bins, only an upper bound on the distance is resolved.
The blocks are read from tables/blocks/ (bootblocks_io.py).
Usage: python3 make_bootblocks_all.py RESULTS_BEST_DIR. Writes tables/bootblocks_all.tex and tables/bootblocks_all.csv."""
import os, sys
import numpy as np, pandas as pd
from scipy.spatial.distance import pdist

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..")); sys.path.insert(0, H)
R = sys.argv[1]
from predictions_check import require; require(R, "make_bootblocks_all.py")
import models as Mod
import bootblocks_io
from fmtpct import board_order
from make_bootstrap_boards import B  # the leaderboards, their metric and the winner's published score

KS, NB, NBATCH = (25, 50, 100), 100000, 10


def corr_length(xy, e, rng, dmax, nmax=3000, nbins=40):
    """Smallest distance at which the binned empirical correlogram of the errors falls below 0.1 (bins of equal width up
    to dmax); returns (distance, True) when the correlation is already below 0.1 in the first bin, an upper bound."""
    s = rng.choice(len(e), min(nmax, len(e)), replace=False); x, v = xy[s], e[s] - e[s].mean()
    dist = pdist(x); i, j = np.triu_indices(len(s), 1); keep = dist < dmax; dist, prod = dist[keep], (v[i] * v[j])[keep]
    edges = np.linspace(0, dmax, nbins + 1); var = v.var()
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        m = (dist >= a) & (dist < b)
        if m.sum() >= 30 and prod[m].mean() / var < 0.1: return b, k <= 1  # upper edge of the bin; within the first two bins only a bound
    return dmax, False


def width(xy, lab):
    return float(np.median([2 * np.sqrt(((xy[lab == b] - xy[lab == b].mean(0)) ** 2).sum(1).mean()) for b in np.unique(lab)]))


rows = []
for lab_, ds, met, win in B:
    rng = np.random.default_rng(1)
    Mod.set_dataset(ds); d, _ = Mod.load(ds)
    M = pd.read_csv(os.path.join(R, ds, "metrics.csv")); M = M[(M.scheme == "holdout") & ~M.model.str.startswith("Bayesian")]
    M["fam"] = M.model.map(Mod.FAMILY_BY_NAME); col = "MAE_mean" if met == "mae" else "RMSE_mean"
    best = M[M.fam != "Baselines"].sort_values(col).iloc[0]
    cls = {c.name: c.__name__ for c in Mod.ALL_MODELS}
    p = pd.read_csv(os.path.join(R, ds, "cache", f"{cls[best.model]}__holdout_0_0.csv"), usecols=["idx", "obs", "pred"]).sort_values("idx")
    e = (p.obs - p.pred).to_numpy(); xy = d.loc[p.idx, ["x", "y"]].to_numpy()
    f = (lambda v: np.abs(v).mean()) if met == "mae" else (lambda v: np.sqrt((v ** 2).mean()))
    out = {"leaderboard": lab_, "entry": Mod.SHORT_BY_NAME[best.model], "n_test": len(e), "rel": 100 * (f(e) / win - 1)}
    for K in KS:
        blk = bootblocks_io.blocks(ds, p.idx.values, xy, K)
        v = np.abs(e) if met == "mae" else e ** 2                       # per-location loss; the score of a resample pools them
        tot, cnt = np.bincount(blk, v, K), np.bincount(blk, minlength=K).astype(float)
        Bi = rng.integers(0, K, (NB, K)); m = tot[Bi].sum(1) / cnt[Bi].sum(1)
        x = 100 * ((m if met == "mae" else np.sqrt(m)) / win - 1)
        lo, hi = np.percentile(x, [2.5, 97.5])
        mc = [np.std([np.percentile(c, q) for c in np.array_split(x, NBATCH)], ddof=1) / np.sqrt(NBATCH) for q in (2.5, 97.5)]
        out[f"lo{K}"], out[f"hi{K}"], out[f"mcse_lo{K}"], out[f"mcse_hi{K}"] = lo, hi, mc[0], mc[1]
        if K == 50: out["block_width"] = width(xy, blk)
    out["corr_length"], out["corr_upper"] = corr_length(xy, e, np.random.default_rng(2), 2 * out["block_width"])
    out["ratio"] = out["block_width"] / out["corr_length"]; out["max_mcse"] = max(out[f"mcse_{a}{K}"] for a in ("lo", "hi") for K in KS)
    rows.append(out); print(lab_, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k != "leaderboard"}, flush=True)

T = pd.DataFrame(rows); T = T.iloc[sorted(range(len(T)), key=lambda i: board_order(T.leaderboard[i]))].reset_index(drop=True)
T.to_csv(os.path.join(H, "tables", "bootblocks_all.csv"), index=False, float_format="%.4f")


def num(v):
    return f"{v:+.2f}" if abs(v) < 1 else f"{v:+.1f}"


def iv(lo, hi):
    s = f"$[{num(lo)}, {num(hi)}]$"
    return rf"{{\boldmath{s}}}" if hi < 0 or lo > 0 else s


L = [r"\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
     r"\caption{Sensitivity of the block bootstrap to the number of $k$-means blocks, on every leaderboard: marginal 95\% "
     r"percentile interval (\%) of the score of our best entry relative to the original winner's published score, with 25, "
     r"50 and 100 blocks of the test locations (100{,}000 resamples each, drawn independently of the 10{,}000 of "
     r"Figure~\ref{fig:bootstrap}, so the 50-block column differs from it by Monte Carlo error; the Monte Carlo standard error "
     r"of every limit here is at most " + f"{T.max_mcse.max():.2f}" + r" percentage points; limits within one percentage point of zero are given to two "
     r"decimals). $n$: test locations; vs winner: the score of our best entry relative to the original winner (\%); "
     r"width/corr.: median width of the 50 blocks divided by the distance at which the correlation of that entry's errors "
     r"falls below 0.1 ($\geq$: the correlation falls below 0.1 within the shortest distances resolved, about the spacing of "
     r"the test locations, so the ratio is a lower bound). Bold: the interval excludes zero.}\label{tab:bootblocks_all}",
     r"\begin{tabular}{llrrrlll}\toprule",
     r"Leaderboard & Best entry & $n$ & vs winner & width/corr. & 25 blocks & 50 blocks & 100 blocks \\ \midrule"]
for _, r in T.iterrows():
    L.append(f"{r.leaderboard} & {r.entry.replace('&', chr(92) + '&')} & " + f"{r.n_test:,}".replace(",", "{,}")
             + f" & ${num(r.rel)}$ & {'$\\geq$' if r.corr_upper else ''}{r.ratio:.1f} & " + " & ".join(iv(r[f'lo{K}'], r[f'hi{K}']) for K in KS) + r" \\")
L += [r"\bottomrule\end{tabular}\end{table}"]
open(os.path.join(H, "tables", "bootblocks_all.tex"), "w").write("\n".join(L) + "\n")
print("tables/bootblocks_all.tex written")

"""Diagnostics quoted in the text, reproducible from the stored results:
(1) rank agreement between the selected inner cross-validation score and the test score across TUNED models (models with a
single configuration, such as the linear trend, are excluded), per leaderboard (on MODIS every tuned model, both DeepKriging-P entries included, is tuned on the cloud-mask folds), and for
the archived k-means-fold tuning;
(2) ratio of inner-CV to test error on MODIS;
(3) MODIS block-bootstrap sensitivity to the number of k-means blocks (writes tables/bootblocks.tex) and the size of the
connected test gaps.
Usage: python3 make_diagnostics.py RESULTS_TUNED_DIR RESULTS_BEST_DIR [ARCHIVE_TUNED_HEATON_DIR]"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy import ndimage

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, ".."))
import models as M
import bootblocks_io
TUN, BEST = sys.argv[1], sys.argv[2]; ARCH = sys.argv[3] if len(sys.argv) > 3 else None
from predictions_check import require; require(BEST, "make_diagnostics.py")
DS = ["sic97", "sic2004", "sic2004e", "heaton", "kaust1a1", "kaust1a2", "kaust3a1z1", "kaust3a1z2", "kaust3a2z1", "kaust3a2z2"]


def score(f, mae):
    d = pd.read_csv(f, usecols=["obs", "pred"]); e = d.obs - d.pred
    return e.abs().mean() if mae else np.sqrt((e ** 2).mean())


def pairs(tdir, mae, exclude=()):
    out = []
    for j in glob.glob(os.path.join(tdir, "tuning", "*__holdout_0_0.json")):
        m = os.path.basename(j).split("__")[0]; r = json.load(open(j))
        f = os.path.join(tdir, "cache", f"{m}__holdout_0_0.csv")
        if m in exclude or len(r["configs"]) < 2 or not os.path.exists(f): continue
        cv = r["scores"][r["best"]]
        if np.isfinite(cv): out.append((m, cv, score(f, mae)))
    return out


print("(1) Spearman rank correlation, selected inner-CV score vs test score, tuned models")
for ds in DS:
    p = pairs(os.path.join(TUN, ds), ds.startswith("sic2004"))
    print(f"  {ds:11s} rho={spearmanr([x[1] for x in p], [x[2] for x in p]).correlation:+.2f} n={len(p)}")
p = pairs(os.path.join(TUN, "heaton"), False)
r = np.array([x[1] / x[2] for x in p])
print(f"(2) MODIS inner/test error ratio: median {np.median(r):.2f}, range {r.min():.2f}-{r.max():.2f}; "
      + ", ".join(f"{m} {a / b:.2f}" for m, a, b in sorted(p, key=lambda x: x[2])[:3]))
if ARCH:
    q = pairs(ARCH, False)
    print(f"  heaton, archived k-means folds: rho={spearmanr([x[1] for x in q], [x[2] for x in q]).correlation:+.2f} n={len(q)} "
          f"(models with archived test predictions only)")

# (3) bootstrap sensitivity on MODIS
M.set_dataset("heaton"); d, _ = M.load("heaton")
P = {m: pd.read_csv(os.path.join(BEST, "heaton", "cache", f"{m}__holdout_0_0.csv")).sort_values("idx") for m in ("GCNLabel", "UniversalKriging")}
idx = P["GCNLabel"].idx.values; xy = d.loc[idx, ["x", "y"]].to_numpy()
E = {m: (p.obs - p.pred).to_numpy() for m, p in P.items()}; win = 1.53


def boot(blocks, nb=100000, seed=0):
    """Paired resamples of whole blocks: RMSE of GCN-L and of KED on the same resamples (columns)."""
    K = int(blocks.max()) + 1; rng = np.random.default_rng(seed); Bi = rng.integers(0, K, (nb, K))
    cnt = np.bincount(blocks, minlength=K).astype(float)[Bi].sum(1)
    return np.stack([np.sqrt(np.bincount(blocks, E[m] ** 2, K)[Bi].sum(1) / cnt) for m in ("GCNLabel", "UniversalKriging")], 1)


NBATCH = 10
fl = lambda v: f"{v:+.2f}" if abs(v) < 1 else f"{v:+.1f}"
MC = []


def ci(x):
    x = 100 * (x - 1); lo, hi = np.percentile(x, [2.5, 97.5])
    MC.extend(np.std([np.percentile(c, q) for c in np.array_split(x, NBATCH)], ddof=1) / np.sqrt(NBATCH) for q in (2.5, 97.5))
    s = f"$[{fl(lo)}, {fl(hi)}]$"; return rf"{{\boldmath{s}}}" if hi < 0 or lo > 0 else s


rows = []
for K in (10, 25, 50, 100):
    S = boot(bootblocks_io.blocks("heaton", idx, xy, K))
    rows.append(f"{K} & {ci(S[:, 1] / win)} & {ci(S[:, 0] / S[:, 1])}" + r" \\")
L = [r"\begin{table}[!t]\centering\small", r"\caption{MODIS: sensitivity of the block-bootstrap intervals to the number of $k$-means blocks (100{,}000 resamples, drawn independently of the 10{,}000 of Figure~\ref{fig:bootstrap}, so the 50-block row differs from it by Monte Carlo error; Monte Carlo standard error of every limit at most " + f"{max(MC):.2f}" + r" percentage points; limits within one percentage point of zero are given to two decimals; bold: the interval excludes zero). Marginal 95\% interval for the score of kriging with external drift relative to the SPDE approach (1.53\,$^\circ$C), and paired 95\% interval for the graph network with masked labels relative to KED (\%); the marginal intervals of the graph network are in Table~\ref{tab:bootblocks_all}.}",
     r"\label{tab:bootblocks}", r"\begin{tabular}{rll}\toprule", r"Blocks & KED & GCN-L vs KED \\ \midrule"] + rows
L += [r"\bottomrule\end{tabular}\end{table}"]
open(os.path.join(H, "tables", "bootblocks.tex"), "w").write("\n".join(L) + "\n")
h = pd.read_csv(os.path.join(H, "..", "data", "heaton", "all_sat_temps.csv"))
lat, lon = np.sort(h.Lat.unique()), np.sort(h.Lon.unique()); G = np.zeros((len(lat), len(lon)), bool)
G[np.searchsorted(lat, d.lat.values[idx]), np.searchsorted(lon, d.lon.values[idx])] = True
lab, n = ndimage.label(G); sz = np.bincount(lab.ravel())[1:]
print(f"(3) tables/bootblocks.tex written; {n} connected test gaps, largest {sz.max()} of {len(idx)} pixels")

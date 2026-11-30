"""MODIS and its simulated version, by distance from each test pixel to the nearest training pixel (grid cells of 0.84 km):
the number of entrants whose test RMSE is within 5% of the best entrant's in each distance bin.
Writes ../results_best/<ds>/by_distance.csv (RMSE per distance bin for every entrant, pixel counts, share of the squared
error, and a paired block-bootstrap interval for the two leading entries per bin) and figs/gap_distance.png.

usage: cd paper && python3 make_gapdist_fig.py <PRED>/results_best   (per-pixel test predictions in <PRED>/results_best/<ds>/cache)
"""
import os, sys, glob
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import bootblocks_io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, "..")
sys.path.insert(0, ROOT); sys.path.insert(0, H)
import models as Mod
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"  # as in make_leaderboard_fig.py (which draws on import)
FAM = [("Kriging & GPs", "Kriging / GP", "#2a78d6", "o"), ("Tree-based", "Tree-based", "#eb6834", "s"),
       ("Neural networks", "Neural networks", "#1baf7a", "^"), ("Generative", "Generative", "#eda100", "D"),
       ("Graph NNs", "Graph NNs", "#e87ba4", "v"), ("Foundation models", "Foundation models", "#6250d6", "P"),
       ("Baselines", "Baselines", "#8a8a8a", "x")]

PRED = os.path.abspath(sys.argv[1])
from predictions_check import require; require(PRED, "make_gapdist_fig.py")
SHORT = {"Universal kriging (KED)": "KED", "Gaussian process (ARD Matern)": "Gaussian process", "TabICL v2 (tabular foundation model)": "TabICL",
         "RF + residual kriging": "RF + residual kriging", "Diffusion (conditional DDPM)": "diffusion"}
EDGES = [0, 1.5, 3.5, 7.5, np.inf]
LAB = ["1", "2–3", "4–7", "8+"]  # one deep bin: split at 16 cells, the deepest bin held only 6% of the test pixels
NB, NBLK = 2000, 50


def bins(ds):
    d, _ = Mod.load(ds)
    tr, te = d[d.split == "train"], d[d.split == "test"]
    # distance in grid cells: rows and columns of the regular MODIS grid (cells are 0.84 km by 1.03 km, not square), and
    # the number of cells between a test pixel and the nearest training pixel along rows or columns (Chebyshev distance)
    col = pd.Index(np.sort(d.lon.round(6).unique())).get_indexer(d.lon.round(6))
    row = pd.Index(np.sort(d.lat.round(6).unique())).get_indexer(d.lat.round(6))
    g = pd.DataFrame({"c": col, "r": row}, index=d.index)
    dist = cKDTree(g.loc[tr.index].values).query(g.loc[te.index].values, p=np.inf)[0]
    cell = float(np.median(np.diff(np.sort(d.lon.round(6).unique()))))
    b = pd.Series(pd.cut(dist, EDGES, labels=LAB), index=te.index)
    blk = pd.Series(bootblocks_io.blocks(ds, te.index.values, te[["x", "y"]].values, NBLK, n_init=4, tag="_gapdist"), index=te.index)
    return te.lz, b, blk, cell


def errors(ds, obs):
    E = {}
    for f in sorted(glob.glob(os.path.join(PRED, ds, "cache", "*__holdout_0_0.csv"))):
        if os.path.basename(f).split("__")[0] not in {c_.__name__ for c_ in Mod.ALL_MODELS if Mod.applies(c_, ds)}: continue  # entrants only
        c = pd.read_csv(f, usecols=["model", "idx", "obs", "pred"])
        e = pd.Series(c.pred.values - c.obs.values, index=c.idx.values).reindex(obs.index)
        assert np.allclose(c.obs.values, obs.reindex(c.idx.values).values, atol=1e-2), f
        E[c.model.iloc[0]] = e
    return E


def table(ds):
    obs, b, blk, cell = bins(ds)
    E = errors(ds, obs)
    rows = []
    for m, e in E.items():
        r = {"model": m, "family": Mod.FAMILY_BY_NAME.get(m, ""), "all": float(np.sqrt((e ** 2).mean()))}
        for l in LAB: r[l] = float(np.sqrt((e[b == l] ** 2).mean()))
        tot = (e ** 2).sum()
        for l in LAB: r["share_" + l] = float((e[b == l] ** 2).sum() / tot)
        rows.append(r)
    T = pd.DataFrame(rows).sort_values("all").reset_index(drop=True)
    T.loc[len(T)] = {"model": "n_test_pixels", **{l: int((b == l).sum()) for l in LAB}, "all": int(len(b))}
    # paired block bootstrap, per bin, of the RMSE ratio of the two leading entries overall
    a, c = T.model.iloc[0], T.model.iloc[1]
    rng = np.random.default_rng(0)
    for l in LAB:
        s = b == l
        g1 = (E[a][s] ** 2).groupby(blk[s]).sum(); g0 = (E[c][s] ** 2).groupby(blk[s]).sum()
        k = g1.index.values; v = []
        for _ in range(NB):
            i = rng.choice(k, len(k)); v.append(np.sqrt(g1.loc[i].sum() / g0.loc[i].sum()))
        T.loc[len(T)] = {"model": f"ratio {a} / {c}", l: float(np.sqrt(g1.sum() / g0.sum())),
                         "family": f"[{np.quantile(v, .025):.4f}, {np.quantile(v, .975):.4f}]"}
    T.to_csv(os.path.join(ROOT, "results_best", ds, "by_distance.csv"), index=False)
    print(ds, "grid cells by row and column")
    return T[T.family.isin([f[0] for f in FAM])], T[T.model == "n_test_pixels"].iloc[0], E, b, blk


# How many entrants are effectively as good as the best one: per distance bin, the number of entrants (all
# families, baselines included) whose RMSE is within 5% of the best entrant's in that bin.
TOL = 0.05
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True, constrained_layout=True)
x = np.arange(len(LAB))
for ax, ds, title in zip(axs, ("heaton", "heatonsim"), ("MODIS", "MODIS simulated")):
    T, n, E, b, blk = table(ds)
    c = [int(((T[l].astype(float) / T[l].astype(float).min() - 1) <= TOL).sum()) for l in LAB]
    ax.bar(x, c, width=0.6, color="#2a78d6" if ds == "heaton" else "#9a998f")
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\n({int(n[l]):,})" for l in LAB], fontsize=6.8, color=MUTED)
    ax.set_title(f"{title} ({len(T)} predictors)", fontsize=8.5, color=INK, loc="left")
    ax.set_xlabel("cells to the nearest training pixel (test pixels)", fontsize=7.2, color=MUTED)
    ax.tick_params(labelsize=6.8, colors=MUTED, length=0); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
axs[0].set_ylim(0, 12); axs[0].set_yticks(range(0, 13, 2))
axs[0].set_ylabel("predictors within 5% of the best", fontsize=7.2, color=MUTED)
fig.savefig(os.path.join(H, "figs", "gap_distance.png"), dpi=300); plt.close(fig)
print("figs/gap_distance.png written")

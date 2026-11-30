"""Sensitivity of the placements to the development-phase additions (Supporting Information).

For every leaderboard, the placement of our best entry
  (a) as reported: all entrants, final protocol;
  (b) with the entrants of the first scoring only (protocol.yaml `added: initial`), final protocol;
  (c) with those entrants and the first-scoring protocol: k-means-block inner folds on MODIS (archived first-round tuning),
      random rather than local context for the foundation models on the large datasets (tuned random-context runs), and
      no extra information on SIC2004 and KAUST2 3a (the test-day-only runs).
Ranks as in the main text (1 + published entries strictly better). Ties are not marked here.

usage: cd paper && python3 make_initial.py <repository with the downloads of release v1.0 unpacked>  ->  tables/initial.tex
"""
from fmtpct import rel as _relpct, pct as _pct
import os, sys
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, "..")
sys.path.insert(0, ROOT)
import verify_claims as V
from tierank import tie_rank

WORK = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else ROOT
INIT = {e["class"] for e in V.PROTO["entrants"] if e.get("added") == "initial"}
GNN = {"GCN", "GCNLabel"}  # initial entrants on the small datasets; on the large ones run only after the other results were known
FM = ("TabPFN", "TabICL")  # initial foundation models whose context changed
LARGE = ["heaton", "heatonsim"] + [d for d in V.ALL if d.startswith("kaust")]
FULLINFO = ["sic2004", "sic2004e", "kaust3a1z1", "kaust3a1z2", "kaust3a2z1", "kaust3a2z2"]


def col(ds):
    return V.BOARDS[ds]["metric"]


def score_cache(path, mae):
    d = pd.read_csv(path, usecols=["obs", "pred"]); e = d.obs - d.pred
    return float(e.abs().mean() if mae else np.sqrt((e ** 2).mean()))


import glob
if not glob.glob(os.path.join(WORK, "results_tuned_ctxrandom", "heaton", "cache", "*.csv")):
    sys.exit(f"make_initial.py: no random-context caches under {WORK}/results_tuned_ctxrandom; unpack the release v1.0 "
             "download first (README.md, L1). tables/initial.tex left unchanged.")

rows = []
for ds in V.ALL:
    M = V.metrics("blind", ds)
    a = V.best("blind", ds)
    init = INIT - GNN if ds in LARGE else INIT
    sub = M[M.cls.isin(init) & (M.scheme == "holdout")]
    b_cls, b = sub.loc[sub[col(ds) + "_mean"].idxmin(), ["cls", col(ds) + "_mean"]]
    b *= V._scale(ds)
    cand = {r.cls: r[col(ds) + "_mean"] * V._scale(ds) for _, r in sub.iterrows()}
    if ds in FULLINFO:  # test-day-only tuned runs replace the merged entries of tuned initial entrants
        T = pd.read_csv(os.path.join(ROOT, "results_testday", "results_tuned", ds, "metrics.csv"))
        T = T[(T.scheme == "holdout") & T.model.map(V.BY_NAME).isin(init)]
        for _, r in T.iterrows(): cand[V.BY_NAME[r.model]] = r[col(ds) + "_mean"] * V._scale(ds)
    if ds in LARGE:  # random context for the foundation models
        for m in FM:
            f = os.path.join(WORK, "results_tuned_ctxrandom", ds, "cache", f"{m}__holdout_0_0.csv")
            if not os.path.exists(f): sys.exit(f"make_initial.py: missing random-context cache {f}")
            cand[m] = score_cache(f, col(ds) == "MAE") * V._scale(ds)
    if ds == "heaton":  # k-means-block tuning of the first round
        K = pd.read_csv(os.path.join(ROOT, "results_archive", "heaton_kmeans_tuning.csv")).dropna(subset=["test_rmse"])
        for _, r in K.iterrows():
            if r.model in init and r.model not in FM: cand[r.model] = r.test_rmse
    c_cls = min(cand, key=cand.get); c = cand[c_cls]
    TR = lambda v: tie_rank(v, list(V.published(ds)), ds)  # '=' marks a tie (main text, Section 3)
    W = min(V.published(ds)); PC = lambda v: _relpct(v, W)
    dd = V.best("default", ds)  # every predictor at its default configuration (also blind)
    rows.append((V.BOOT_LABEL[ds], V.disp(a[0]), PC(a[1]), TR(a[1]), V.disp(b_cls), PC(b), TR(b), V.disp(c_cls), PC(c),
                 TR(c), V.disp(dd[0]), PC(dd[1]), TR(dd[1]), len(V.published(ds)) + 1))
    print(rows[-1])

f = lambda v: f"{v:.4g}"
L = [r"\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
     r"\caption{Sensitivity of the placements to the additions of the development phase (main text, Section~3). Our best entry, its score relative to the original winner and its rank among the published entries: as reported; with only the methods of the first scoring (without gradient boosting, NN-GLS, the neural process, the Vecchia GP, TabPFN-3.5 and deepspat, and without the graph networks on MODIS, its simulated version and KAUST); and with those methods and the protocol of the first scoring (inner folds of $k$-means blocks on MODIS, random context for the foundation models on the large datasets, no extra information on SIC2004 and KAUST2 3a); and, in the last column, with every predictor at its default configuration, also chosen blind to the test set. The coarser DeepKriging enters every column with its configuration tuned on the training data, although it was tuned after the first results were known. `=' marks a tie (main text, Section~3).}",
     r"\label{tab:initial}", r"\resizebox{\textwidth}{!}{\begin{tabular}{lllll}\toprule",
     r"Leaderboard & As reported & First-scoring methods & First-scoring methods and protocol & Every predictor at its default \\ \midrule"]
from fmtpct import board_order
rows = sorted(rows, key=lambda r: board_order(r[0]))  # display in the order of Figure S2
for r in rows:
    lab = r[0].replace("KAUST1 1b ", "").replace("KAUST1 2a ", "").replace("KAUST2 ", "")
    L.append(" & ".join([lab] + [f"{r[k].replace('&', chr(92) + '&')}, {r[k + 1]} ({r[k + 2]})" for k in (1, 4, 7, 10)]) + r" \\")
L += [r"\bottomrule\end{tabular}}\end{table}"]
open(os.path.join(H, "tables", "initial.tex"), "w").write("\n".join(L) + "\n")

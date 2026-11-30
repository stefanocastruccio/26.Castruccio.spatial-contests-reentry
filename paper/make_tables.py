"""Generate LaTeX tables for the paper from the aggregated results: Table S3 (KAUST2 1b/3b), and Figures S10 (tuning) and S12 (coverage);
Tables S1, S2 and S7 are written by make_tables_si.py, run at the end (Figures S1-S4, S6, S8 and S9: make_leaderboard_fig.py, make_rank_figs.py).
Usage: python3 make_tables.py [RESULTS_DIR]  (default ../results2)."""
from fmtpct import rel as _relpct, pct as _pct
import json, os, sys
import yaml
import numpy as np
import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results2")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
from make_tables_data import HEATON  # Heaton et al. (2019), Table 3
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import models as Mod
SHORT = {k: v.replace("&", "\\&") for k, v in Mod.SHORT_BY_NAME.items()}
FAMNAME = Mod.FAMILY_BY_NAME
FAM_ORDER = Mod.FAMILIES

from tierank import tie_rank


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


# coverage of the native 90% intervals on every leaderboard: median over the entrants of each family (Supporting Information Figure S8)
CB = [("sic97", "SIC97"), ("sic2004", "SIC2004 routine"), ("sic2004e", "SIC2004 emergency"), ("heaton", "MODIS"), ("heatonsim", "MODIS simulated"),
      *[(f"kaust21g{i:02d}", f"G{i}") for i in Mod.K1B], ("kaust21ng1", "NG1"), ("kaust21ng2", "NG2"),
      ("kaust1a1", "1a-1"), ("kaust1a2", "1a-2"),
      ("kaust3a1z1", "3a-1 $Z_1$"), ("kaust3a1z2", "3a-1 $Z_2$"), ("kaust3a2z1", "3a-2 $Z_1$"), ("kaust3a2z2", "3a-2 $Z_2$")]
CV = {}
for ds, _ in CB:
    p = os.path.join(R, ds, "uq_metrics.csv")
    if not os.path.exists(p): continue
    ok = {c.name for c in Mod.ALL_MODELS if Mod.applies(c, ds)}
    U = pd.read_csv(p); U = U[(U.track == "native") & (U.scheme == "holdout") & U.model.isin(ok)]
    CV[ds] = U.assign(fam=U.model.map(FAMNAME)).groupby("fam").Cov90.median()
def coverage_figure():
    """Supporting Information Figure S8 (replaces the coverage table): for each leaderboard, the median coverage of the native
    90% intervals over the predictors of each family, one marker per family as in Figure S1; the band marks 85-95%."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STYLE = {"Kriging & GPs": ("Kriging / GP", "#2a78d6", "o"), "Tree-based": ("Tree-based", "#eb6834", "s"),
             "Neural networks": ("Neural networks", "#1baf7a", "^"), "Generative": ("Generative", "#eda100", "D"),
             "Graph NNs": ("Graph NNs", "#e87ba4", "v"), "Foundation models": ("Foundation models", "#6250d6", "P")}
    fams = [f for f in FAM_ORDER if f in STYLE]
    GRP = {"sic97": "Real data and simulated MODIS", f"kaust21g{Mod.K1B[0]:02d}": "First KAUST competition", "kaust1a1": "Second KAUST competition"}
    INK, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
    rows, heads, y = [], [], 0.0
    for ds, lab in CB:
        if ds in GRP:
            if rows: y += 0.5
            heads.append((GRP[ds], y)); y += 1
        rows.append((ds, lab, y)); y += 1
    fig, ax = plt.subplots(figsize=(6.8, 8.0))
    ax.axvspan(85, 95, color=BAND, zorder=0); ax.axvline(90, color=INK, lw=0.9, zorder=1)
    for ds, lab, yy in rows:
        v = [100 * CV[ds][f] for f in fams if ds in CV and f in CV[ds]]
        if v: ax.plot([min(v), max(v)], [yy, yy], color="#d9d8d2", lw=1.0, zorder=1)
        for j, f in enumerate(fams):
            if ds in CV and f in CV[ds]:
                _, c, mk = STYLE[f]
                ax.scatter(100 * CV[ds][f], yy + (j - 2.5) * 0.09, marker=mk, s=26, color=c, edgecolor="white", lw=0.6, zorder=3)
    ax.set_yticks([r[2] for r in rows]); ax.set_yticklabels([r[1] for r in rows], fontsize=7.5, color=INK)
    for g, yh in heads: ax.text(30, yh, g, fontsize=7.5, fontweight="bold", va="center", ha="left")
    ax.set_ylim(y - 0.3, -0.8); ax.set_xlim(30, 101)
    t = list(range(30, 101, 10)); ax.set_xticks(t); ax.set_xticklabels([f"{v}%" for v in t], fontsize=7)
    ax.set_xlabel("coverage of the native 90% predictive intervals on the test set (median over the predictors of each family)", fontsize=7, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    h = [plt.Line2D([], [], marker=STYLE[f][2], ls="", color=STYLE[f][1], mec="white", ms=6, label=STYLE[f][0]) for f in fams]
    h += [plt.Line2D([], [], color=INK, lw=0.9, label="nominal 90%"), plt.Rectangle((0, 0), 1, 1, color=BAND, label="85\u201395%")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(OUT), "figs", "coverage.png"), dpi=300); plt.close(fig)


coverage_figure()

# ---- tuned vs default (equal-budget tuning) ----
CLS2NAME = {c.__name__: c.name for c in Mod.ALL_MODELS}


def tuned_changes(cols):
    """Relative change (%) of the test score from the default configuration to the one selected by tuning, per predictor
    and leaderboard. Default runs: TUNED_DEF (default: the results2 next to R); tuned runs: TUNED_DIR (default: results_tuned
    next to R)."""
    DEFR = os.environ.get("TUNED_DEF", os.path.join(os.path.dirname(os.path.abspath(R)), "results2"))
    RT = os.environ.get("TUNED_DIR", os.path.join(os.path.dirname(os.path.abspath(R)), "results_tuned"))
    V = {}
    for ds, col in cols:
        try:
            a, b = (pd.read_csv(os.path.join(d, ds, "metrics.csv")) for d in (DEFR, RT))
        except FileNotFoundError:
            continue
        a, b = (x[x.scheme == "holdout"].set_index("model")[col] for x in (a, b))
        # the tuned score is that of the tuned configuration that entered the leaderboard: for an entrant whose tuned entry
        # came from a separate tuning run (deepspat, chosen against its learning-rate-only run by inner CV,
        # tools/merge_choices.py), the selected entry in R replaces the record in results_tuned
        ch = os.path.join(R, "choice.csv")
        if os.path.exists(ch):
            C = pd.read_csv(ch); C = C[(C.dataset == ds) & (C.scheme == "holdout") & (C.chosen == "tuned")]
            E = pd.read_csv(os.path.join(R, ds, "metrics.csv")); E = E[E.scheme == "holdout"].set_index("model")[col]
            for cls in C.model:
                n = CLS2NAME.get(cls)
                if n in E.index and n in b.index: b[n] = E[n]
        d = pd.DataFrame({"d": a, "t": b}).dropna(); V[ds] = 100 * (d.t - d.d) / d.d
    return V


def tuned_figure():
    """Supporting Information figure (replaces the former tuning tables): one row per predictor, grouped by family, one cell
    per leaderboard, colored by the change from tuning (blue: tuning helped) and labelled with it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    small = [("sic97", "RMSE_mean", "SIC97"), ("sic2004", "MAE_mean", "SIC2004\nroutine"), ("sic2004e", "MAE_mean", "SIC2004\nemergency")]
    large = [("heaton", "RMSE_mean", "MODIS")] + [(f"kaust{k}", "RMSE_mean", lab) for k, lab in (
        ("1a1", "1a-1"), ("1a2", "1a-2"), ("3a1z1", "3a-1 $Z_1$"), ("3a1z2", "3a-1 $Z_2$"), ("3a2z1", "3a-2 $Z_1$"), ("3a2z2", "3a-2 $Z_2$"))]
    cols = small + large
    V = tuned_changes([(d, c) for d, c, _ in cols])
    models = sorted(set().union(*[v.index for v in V.values()]),
                    key=lambda m: (FAM_ORDER.index(FAMNAME[m]) if FAMNAME[m] in FAM_ORDER else 99, m))
    INK, MUTED, EMPTY = "#0b0b0b", "#52514e", "#d9d8d2"
    cmap = LinearSegmentedColormap.from_list("tuning", ["#1f5fae", "#8fb4e3", "#f4f3ef", "#f2b38c", "#c4501a"])
    norm = TwoSlopeNorm(vcenter=0, vmin=-50, vmax=50)
    ys, heads, y, prev = [], [], 0.0, None
    for m in models:
        if FAMNAME[m] != prev:
            if prev is not None: y += 0.5
            heads.append((FAMNAME[m], y)); y += 1; prev = FAMNAME[m]
        ys.append(y); y += 1
    xs = [0, 1, 2] + [3.4 + i for i in range(len(large))]
    fig, ax = plt.subplots(figsize=(6.8, 8.4))
    for yy, m in zip(ys, models):
        for x, (ds, _, _) in zip(xs, cols):
            v = V.get(ds, pd.Series(dtype=float)).get(m)
            if v is None or pd.isna(v):
                ax.add_patch(plt.Rectangle((x - 0.47, yy - 0.45), 0.94, 0.9, facecolor="white", edgecolor=EMPTY, lw=0.6))
                ax.text(x, yy, "\u2013", ha="center", va="center", fontsize=6, color=MUTED); continue
            ax.add_patch(plt.Rectangle((x - 0.47, yy - 0.45), 0.94, 0.9, facecolor=cmap(norm(np.clip(v, -50, 50))), edgecolor="none"))
            ax.text(x, yy, "0" if round(v) == 0 else f"{v:+.0f}".replace("-", "\u2212"), ha="center", va="center", fontsize=5.6,
                    color="white" if abs(v) >= 35 else INK)
    for f, yh in heads:
        ax.text(-0.55, yh, f, ha="right", va="center", fontsize=7, fontweight="bold", color=INK)
    ax.set_yticks(ys); ax.set_yticklabels([Mod.SHORT_BY_NAME.get(m, m) for m in models], fontsize=6.6)
    ax.set_xticks(xs); ax.set_xticklabels([c[2] for c in cols], fontsize=6.4)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    ax.text(1, -1.9, "small datasets (MAE for SIC2004)", ha="center", fontsize=7, color=MUTED)
    ax.text(xs[3] + (len(large) - 1) / 2, -1.9, "MODIS and second KAUST competition", ha="center", fontsize=7, color=MUTED)
    ax.set_xlim(-0.6, xs[-1] + 0.5); ax.set_ylim(y - 0.3, -2.4)
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal", fraction=0.025, pad=0.02,
                      aspect=40, ticks=[-50, -25, 0, 25, 50])
    cb.ax.set_xticklabels(["\u2264\u221250%\ntuning helped", "\u221225%", "0", "+25%", "\u2265+50%\ntuning hurt"], fontsize=6.4)
    cb.outline.set_visible(False)
    cb.set_label("change in the test score from the default to the selected configuration", fontsize=7, color=MUTED)
    fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(OUT), "figs", "tuned.png"), dpi=300); plt.close(fig)


tuned_figure()


# KAUST2 1b and 3b (Supporting Information only; protocol.yaml supplementary_leaderboards): default configurations, ranked
# against the published table of each dataset and variable. Bootstrap intervals, where computed (paper/tables/kaust_b_bootstrap.csv).
def kaust_b_table():
    proto = yaml.safe_load(open(os.path.join(ROOT, "protocol.yaml")))["supplementary_leaderboards"]["keys"]
    BT = os.path.join(ROOT, "paper", "tables", "kaust_b_bootstrap.csv")
    BT = pd.read_csv(BT).set_index(["key", "role"]) if os.path.exists(BT) else None
    fams_kgp = "Kriging & GPs"
    rows = []
    for k in proto:
        ds = k["dataset"]; f = os.path.join(ROOT, "results2", ds, "metrics.csv")
        if not os.path.exists(f): continue
        col = ds[5:].rstrip("f")
        L = pd.read_csv(os.path.join(ROOT, "data", "kaust", f"leaderboard_{col[:2]}.csv"))[["team", col]].dropna()
        pub = L[col].to_numpy(); w = L.loc[L[col].idxmin()]
        M = pd.read_csv(f); M = M[(M.scheme == "holdout") & M.RMSE_mean.notna()].sort_values("RMSE_mean")
        M = M[M.model.map(FAMNAME) != "Baselines"]
        def cell(r, role):
            rel = 100 * (r.RMSE_mean / w[col] - 1); rk = 1 + int((pub < r.RMSE_mean).sum())
            ci = ""
            if BT is not None and (ds, role) in BT.index:
                b = BT.loc[(ds, role)]; ci = f" [{b.lo_pct:+.1f}, {b.hi_pct:+.1f}]"
            return f"{SHORT.get(r.model, r.model)} & {_pct(rel, unit=False)}{ci.replace('-', '$-$')} & {rk}/{len(pub) + 1}"
        lab = k["label"].replace("KAUST ", "").replace(" Z1", " $Z_1$").replace(" Z2", " $Z_2$")
        rows.append(f"{lab} & {w.team} & {cell(M.iloc[0], 'best')} & "
                    f"{cell(M[M.model.map(FAMNAME) == fams_kgp].iloc[0], 'kgp_noci')} \\\\")
    if not rows: return
    T = [r"\begin{table}[!t]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
         r"\caption{Sub-competitions 1b and 3b of the second KAUST competition \citep{abdulah2022}: ten times the training size of "
         r"1a and 3a (900{,}000 training locations in 1b, 450{,}000 in 3b), with every predictor at its default configuration "
         r"(not tuned); -cov: with the other variable as the optional covariate. RMSE of our best entry and of our best kriging or Gaussian process entry relative to the original winner "
         r"(\%), with the marginal 95\% block-bootstrap interval of our best entry as in Figure~\ref{fig:bootstrap}, and the rank among the published teams ($N$: teams plus one). "
         r"deepspat failed on all eight. In 3b every predictor that accepts a covariate uses the other variable of the pair (without tuning there is no choice with or without it).}",
         r"\label{tab:kaustb}", r"\begin{tabular}{lllrrlrr}\toprule",
         r" & Original & \multicolumn{3}{c}{Our best entry} & \multicolumn{3}{c}{Best kriging/GP} \\"
         r" \cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Leaderboard & winner & Model & vs winner (\%) & Rank & Model & vs winner (\%) & Rank \\ \midrule"]
    T += rows + [r"\bottomrule\end{tabular}\end{table}"]
    open(os.path.join(OUT, "kaust_b.tex"), "w").write("\n".join(T) + "\n")


kaust_b_table()

# compact leaderboard tables of the Supporting Information (Supporting Information)
import runpy; sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_tables_si.py"), R]; runpy.run_path(sys.argv[0], run_name="__main__")

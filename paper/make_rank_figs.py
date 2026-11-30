"""Rank figures kept in the repository (paper/ADDITIONAL_RESULTS.md): on SIC97, SIC2004 (routine and emergency), MODIS and its simulated version,
every published entry and the best 2026 entry of each family, one row per entry, sorted by score relative to the original
winner (the best published entry), on a logarithmic axis labelled in per cent; values beyond +150% are drawn at the edge. Published entries: gray lines ending in a tick (dotted: competition entries; dash-dot:
post-competition models); ours: solid lines in the family's color ending in the family's marker.
Usage: python3 make_rank_figs.py [RESULTS_DIR]  (default ../results_best). Writes figs/rank_{sic97,sic2004,heaton,heatonsim}.png."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, ".."); D = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT); sys.path.insert(0, H)
import models as Mod
from make_tables_data import HEATON
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results_best")
OUT = os.path.join(H, "figs")
FAM = [("Kriging & GPs", "Kriging / GP", "#2a78d6", "o"), ("Tree-based", "Tree-based", "#eb6834", "s"),
       ("Neural networks", "Neural networks", "#1baf7a", "^"), ("Generative", "Generative", "#eda100", "D"),
       ("Graph NNs", "Graph NNs", "#e87ba4", "v"), ("Foundation models", "Foundation models", "#6250d6", "P")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DOT, DASHDOT = (0, (1, 1.6)), (0, (5, 2, 1, 2))


def ours(ds, col):
    """Best 2026 entry of each family on a leaderboard: [(family label, color, marker, short name, score)]."""
    ok = {c.name for c in Mod.ALL_MODELS if Mod.applies(c, ds)}
    M = pd.read_csv(os.path.join(R, ds, "metrics.csv")); M = M[(M.scheme == "holdout") & M.model.isin(ok) & M[col].notna()]
    M = M.assign(fam=M.model.map(Mod.FAMILY_BY_NAME))
    out = []
    for f, lab, c, mk in FAM:
        S = M[M.fam == f]
        if len(S): r = S.sort_values(col).iloc[0]; out.append((lab, c, mk, Mod.SHORT_BY_NAME[r.model], r[col]))
    return out


def panel(ax, pub, post, mine, xlabel, fs=7.4, cap=150):
    """pub, post: [(label, score)]; mine: output of ours(); scores in the same units. One row per entry, best first.
    Entries beyond +cap% are drawn at the edge with their value printed."""
    w = min(s for _, s in pub)  # x: log of the score ratio to the winner, labelled in per cent
    C = np.log(1 + cap / 100); X = lambda s: min(np.log(s / w), C); V = lambda s: 100 * (s / w - 1)
    rows = [(X(s), l, "pub", None, V(s)) for l, s in pub] + [(X(s), l, "post", None, V(s)) for l, s in post]
    rows += [(X(s), n, "ours", (c, mk), V(s)) for lab, c, mk, n, s in mine]
    rows.sort(key=lambda t: t[0])
    n = len(rows)
    for i, (x, lab, kind, cm, v) in enumerate(rows):
        y = n - 1 - i; c, mk = cm if cm else (None, None)
        if v > cap + 1e-9: ax.text(x, y, f"  {v:+.0f}%", fontsize=fs - 0.6, color=MUTED, va="center", ha="left")
        if kind == "ours":
            ax.plot([0, x], [y, y], color=c, lw=2.0, solid_capstyle="butt", zorder=2)
            ax.scatter(x, y, marker=mk, s=44, color=c, edgecolor="white", lw=0.8, zorder=3)
        else:
            ax.plot([0, x], [y, y], color=MUTED, lw=1.4, ls=DOT if kind == "pub" else DASHDOT, dash_capstyle="round", zorder=2)
            ax.scatter(x, y, marker="|", s=90, color=MUTED, lw=1.5, zorder=3)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    xs = [t[0] for t in rows]; lo = min(min(xs), 0); hi = max(xs); span = hi - lo
    ax.set_xlim(lo - 0.04 * span, hi + (0.16 if any(t[4] > cap + 1e-9 for t in rows) else 0.04) * span); ax.set_ylim(-0.8, n - 0.2)
    cand = ((-20, -10, 0, 5, 10, 15) if hi < np.log(1.16) else (-20, -10, 0, 5, 10, 25) if hi < np.log(1.3) else (-20, -10, 0, 10, 25, 50, 100) if hi < np.log(2.0)
            else (-20, -10, 0, 25, 50, 100, 150))  # fewer ticks on wider ranges
    T = [p for p in cand if lo - 0.04 * span <= np.log(1 + p / 100) <= hi + 0.04 * span]
    ax.set_xticks([np.log(1 + p / 100) for p in T])
    ax.set_yticks([n - 1 - i for i in range(n)]); ax.set_yticklabels([t[1] for t in rows], fontsize=fs, color=INK)
    for tl, t in zip(ax.get_yticklabels(), rows):
        if t[2] == "ours": tl.set_fontweight("bold")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "winner" if abs(v) < 1e-9 else f"{100 * (np.exp(v) - 1):+.0f}%"))
    ax.set_xlabel(xlabel, fontsize=fs, color=MUTED)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED); ax.tick_params(axis="x", colors=MUTED, labelsize=fs - 0.4); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)


def legend(fig, post, mine_any):
    h = [plt.Line2D([], [], color=MUTED, lw=1.4, ls=DOT, marker="|", ms=8, mew=1.5, label="published entries")]
    if post: h.append(plt.Line2D([], [], color=MUTED, lw=1.4, ls=DASHDOT, marker="|", ms=8, mew=1.5, label="post-competition models"))
    h += [plt.Line2D([], [], marker=mk, color=c, lw=2.0, ms=6, label=f"{lab} (best 2026 entry)") for lab, c, mk, *_ in mine_any]
    fig.legend(handles=h, fontsize=7, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300); plt.close(fig); print("wrote", name)


EN = pd.read_csv(os.path.join(D, "sic97", "entries.csv"))
m = ours("sic97", "RMSE_mean")
fig, ax = plt.subplots(figsize=(6.4, 6.6))
panel(ax, [(r.label, r.RMSE) for r in EN[EN.when == 1997].itertuples()], [(r.label, r.RMSE) for r in EN[EN.when == 2003].itertuples()], m,
      "RMSE relative to the original winner (log scale)")
legend(fig, True, m); fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, "rank_sic97.png")

E = pd.read_csv(os.path.join(D, "sic2004", "table4_results.csv"))
lab = [f"{r.author} ({r.type})" for r in E.itertuples()]
fig, axs = plt.subplots(1, 2, figsize=(6.8, 7.6))
for ax, ds, col, title in ((axs[0], "sic2004", "MAE1", "Routine day"), (axs[1], "sic2004e", "MAE2", "Emergency")):
    panel(ax, list(zip(lab, E[col])), [], ours(ds, "MAE_mean"), "MAE relative to the original winner (log scale)", fs=6.2,
          cap=15 if ds == "sic2004" else 150)  # routine day: 27 of 31 submissions within +10%, four far behind
    ax.set_title(title, fontsize=8, color=INK, loc="left")
legend(fig, False, ours("sic2004", "MAE_mean")); fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "rank_sic2004.png")

for ds, pub, name in (("heaton", [(n, b) for n, a, b, c, v, t, k in HEATON], "rank_heaton.png"),
                      ("heatonsim", [(r.method, r.RMSE) for r in pd.read_csv(os.path.join(D, "heaton_sim", "leaderboard.csv")).itertuples()],
                       "rank_heatonsim.png")):
    m = ours(ds, "RMSE_mean")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    panel(ax, pub, [], m, "RMSE relative to the best published entry (log scale)")
    legend(fig, False, m); fig.tight_layout(rect=(0, 0.14, 1, 1)); save(fig, name)

"""Figure: the leaderboards re-entered (twenty-nine). For each leaderboard, the published entries (gray ticks) and the best 2026
entry of each model family (colored markers, one shape per family), as score relative to the original winner.
Usage: python3 make_leaderboard_fig.py [RESULTS_DIR]  (default ../results2). Writes figs/leaderboards.png, leaderboards_all.png
finishing.png (Supporting Information Figure S2: the rank our best entry would have obtained on each leaderboard) and
bootstrap.png (Figure S5: block-bootstrap intervals, from tables/bootstrap_rows.csv)."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "data")
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "..", "results2")
sys.path.insert(0, os.path.join(H, ".."))
import models as Mod
from make_tables_data import HEATON  # published MODIS scores (kept in one place)
import verify_claims as V  # bootstrap intervals of our best entries (paper/tables/bootstrap_rows.csv)

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FAM = [("Kriging & GPs", "Kriging / GP", "#2a78d6", "o"), ("Tree-based", "Tree-based", "#eb6834", "s"),
       ("Neural networks", "Neural networks", "#1baf7a", "^"), ("Generative", "Generative", "#eda100", "D"),
       ("Graph NNs", "Graph NNs", "#e87ba4", "v"), ("Foundation models", "Foundation models", "#6250d6", "P")]

boards = []  # (label, dataset, metric column, published scores)
e97 = pd.read_csv(os.path.join(D, "sic97", "entries.csv")); e97 = e97[e97.when == 1997]
boards.append(("SIC97 (RMSE)", "sic97", "RMSE_mean", list(e97.RMSE)))  # entries and ours in 0.1 mm
e04 = pd.read_csv(os.path.join(D, "sic2004", "table4_results.csv"))
boards.append(("SIC2004 routine (MAE)", "sic2004", "MAE_mean", list(e04.MAE1)))
boards.append(("SIC2004 emergency (MAE)", "sic2004e", "MAE_mean", list(e04.MAE2)))
boards.append(("MODIS (RMSE)", "heaton", "RMSE_mean", [b for _, a, b, *_ in HEATON]))
boards.append(("MODIS simulated (RMSE)", "heatonsim", "RMSE_mean", list(pd.read_csv(os.path.join(D, "heaton_sim", "leaderboard.csv")).RMSE)))
k1b = pd.read_csv(os.path.join(D, "kaust2021", "leaderboard_1b.csv")); k2a = pd.read_csv(os.path.join(D, "kaust2021", "leaderboard_2a.csv"))
for i in Mod.K1B:
    boards.append((f"KAUST1 1b G{i} (RMSE)", f"kaust21g{i:02d}", "RMSE_mean", list(k1b[f"dataset{i:02d}"].dropna())))
for i in (1, 2):
    boards.append((f"KAUST1 2a NG{i} (RMSE)", f"kaust21ng{i}", "RMSE_mean", list(k2a[f"dataset0{i}"].dropna())))
l1 = pd.read_csv(os.path.join(D, "kaust", "leaderboard_1a.csv")); l3 = pd.read_csv(os.path.join(D, "kaust", "leaderboard_3a.csv"))
for k, lab in (("1a1", "KAUST2 1a-1"), ("1a2", "KAUST2 1a-2")):
    boards.append((f"{lab} (RMSE)", f"kaust{k}", "RMSE_mean", list(l1[k])))
for k, lab in (("3a1z1", "KAUST2 3a-1 $Z_1$"), ("3a1z2", "KAUST2 3a-1 $Z_2$"), ("3a2z1", "KAUST2 3a-2 $Z_1$"), ("3a2z2", "KAUST2 3a-2 $Z_2$")):
    boards.append((f"{lab} (RMSE)", f"kaust{k}", "RMSE_mean", list(l3[k])))

# main text: the four real leaderboards and representatives of the simulated ones (KAUST1: the Gaussian field on which our
# best entry places lowest, G3, and both non-Gaussian fields; KAUST2: the nonstationary-covariance field 1a-2 and the
# bivariate field 3a-1 Z1 with the one resolved win). Supporting Information: all of them.
MAIN = ["sic97", "sic2004", "sic2004e", "heaton", "heatonsim", "kaust21g03", "kaust21ng1", "kaust21ng2", "kaust1a2", "kaust3a1z1"]


def short(lab, ds):
    """Group heading and short row label of a leaderboard (labels of the paper, without competition prefixes)."""
    if ds.startswith("kaust21g"): return "First KAUST competition, 1b", f"G{int(ds[8:])}"
    if ds.startswith("kaust21ng"): return "First KAUST competition, 2a", f"NG{ds[-1]}"
    if ds.startswith("kaust"): return "Second KAUST competition", lab.replace("KAUST2 ", "").replace(" (RMSE)", "")
    return "Real data and simulated MODIS", lab.replace(" (RMSE)", "").replace(" (MAE)", "")  # scores named in the caption


def draw(boards, fname, figsize, grouped=False, fs=7.5):
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    lo, hi = 0.79, 2.5
    # vertical positions: one row per leaderboard; with grouped=True, a heading row before each group
    ys, labels, heads, y, prev = [], [], [], 0.0, None
    for lab, ds, *_ in boards:
        g, sl = short(lab, ds) if grouped else (None, lab)
        if grouped and g != prev:
            if prev is not None: y += 0.5
            heads.append((g, y)); y += 1.0; prev = g
        ys.append(y); labels.append(sl); y += 1.0
    ymax = y - 1.0
    for i, (lab, ds, col, ent) in enumerate(boards):
        y = ymax - ys[i]
        win = min(ent)
        ax.scatter(np.clip(np.array(ent) / win, lo, hi), np.full(len(ent), y), marker="|", s=90, color="#9a998f", lw=1.1, zorder=2)
        M = pd.read_csv(os.path.join(R, ds, "metrics.csv"))
        M = M[(M.scheme == "holdout")]
        for j, (fam, _, c, mk) in enumerate(FAM):
            s = M[M.model.map(Mod.FAMILY_BY_NAME) == fam][col]
            if s.empty: continue
            r = s.min() / win
            ax.scatter(min(max(r, lo), hi), y + (j - 2.5) * 0.09, marker=mk, s=26, color=c, edgecolor="white", lw=0.6, zorder=3)
        # 95% marginal block-bootstrap interval of our best entry on this leaderboard (Figure S5)
        k = min(("kgp", "other"), key=lambda k: V.boot(ds, k + "_rel"))
        lo_ci, hi_ci = (1 + x / 100 for x in V.boot(ds, k + "_ci"))
        ax.plot([max(lo_ci, lo), min(hi_ci, hi)], [y - 0.32, y - 0.32], color=INK, lw=1.0, solid_capstyle="butt", zorder=4)
        for xv in (lo_ci, hi_ci):
            if lo <= xv <= hi: ax.plot([xv, xv], [y - 0.39, y - 0.25], color=INK, lw=1.0, zorder=4)
    ax.axvline(1, color=INK, lw=0.8, zorder=1)
    ax.set_yticks([ymax - v for v in ys]); ax.set_yticklabels(labels, fontsize=fs, color=INK)
    for g, yh in heads:
        ax.text(0.0, ymax - yh, g, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=fs, color=INK,
                fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
    if grouped: ax.set_ylim(-0.8, ymax + 0.8)
    ax.set_xscale("log"); ax.set_xlim(lo, hi * 1.03)
    t = [0.8, 0.9, 1, 1.1, 1.25, 1.5, 2, 2.5]
    ax.set_xticks(t); ax.set_xticklabels(["−20%", "−10%", "winner", "+10%", "+25%", "+50%", "+100%", "≥+150%"], fontsize=fs); ax.minorticks_off()
    ax.set_xlabel("score relative to the original winner (lower is better)", fontsize=8, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED); ax.tick_params(colors=MUTED, length=0)
    h = [plt.Line2D([], [], marker="|", ls="", color="#9a998f", ms=9, mew=1.1, label="published entries"),
         plt.Line2D([], [], color=INK, lw=1.0, label="95% interval, our best entry")]
    h += [plt.Line2D([], [], marker=mk, ls="", color=c, mec="white", ms=6, label=n) for _, n, c, mk in FAM]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.07 if grouped else -0.13), ncol=4, frameon=False, fontsize=fs - 0.5, handletextpad=0.3, columnspacing=1.0)
    fig.savefig(os.path.join(H, "figs", fname), dpi=300); plt.close(fig)
    print(f"figs/{fname} written")


def finishing(boards, fname, figsize=(6.8, 8.1), fs=8.5):
    """Supporting Information Figure S2: for each leaderboard a strip of N cells (the published entries plus ours), with our
    best 2026 entry (configuration selected on the training data) in the cell of the rank it would have obtained, colored by
    family; hatched: tie at the published precision (paper/tierank.py). Entering as one team, the single method submitted is
    the tuned model with the lowest inner cross-validation score (results_tuned/<ds>/tuning); where it differs from our best
    entry it is named with the places it loses (it cannot place higher), and an outlined cell marks it where it places lower."""
    from matplotlib.patches import Rectangle
    from tierank import tie_rank
    import glob, json
    col = {f: c for f, _, c, _ in FAM}
    CLS = {c.__name__: c.name for c in Mod.ALL_MODELS}
    RT = os.path.join(os.path.dirname(os.path.abspath(R)), "results_tuned")
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ys, labels, heads, y, prev = [], [], [], 0.0, None
    for lab, ds, *_ in boards:
        g, sl = short(lab, ds)
        if g != prev:
            if prev is not None: y += 0.5
            heads.append((g, y)); y += 1.0; prev = g
        ys.append(y); labels.append(sl); y += 1.0
    ymax = y - 1.0
    for (lab, ds, mcol, ent), yy in zip(boards, ys):
        ok = {c.name for c in Mod.ALL_MODELS if Mod.applies(c, ds) and not c.__name__.startswith("BlackBox")}
        M = pd.read_csv(os.path.join(R, ds, "metrics.csv")); M = M[M.model.isin(ok) & (M.scheme == "holdout")].set_index("model")[mcol]
        b = M.idxmin(); rk = tie_rank(M[b], ent, ds, 0.1 if ds == "sic97" else 1)
        tie = str(rk).startswith("="); k = int(str(rk).lstrip("=")); N = len(ent) + 1; w = 1.0 / N; c = col[Mod.FAMILY_BY_NAME[b]]
        yc = ymax - yy
        for i in range(N):
            if i == k - 1:
                ax.add_patch(Rectangle((i * w + 0.04 * w, yc - 0.34), 0.92 * w, 0.68, facecolor="white" if tie else c, edgecolor=c,
                                       hatch="//////" if tie else None, lw=1.2, zorder=3))
            else:
                ax.add_patch(Rectangle((i * w + 0.04 * w, yc - 0.3), 0.92 * w, 0.6, facecolor="#d9d8d2", edgecolor="none", zorder=2))
        cand = []  # one team: the tuned entrant with the lowest inner cross-validation score
        for j in glob.glob(os.path.join(RT, ds, "tuning", "*__holdout_0_0.json")):
            n = CLS.get(os.path.basename(j).split("__")[0])
            if n not in M.index: continue
            r = json.load(open(j)); cv = r["scores"][r["best"]]
            if np.isfinite(cv): cand.append((cv, n))
        o = min(cand)[1]; orank = tie_rank(M[o], ent, ds, 0.1 if ds == "sic97" else 1); ok = int(str(orank).lstrip("="))
        if ok != k:
            ax.add_patch(Rectangle(((ok - 1) * w + 0.04 * w, yc - 0.34), 0.92 * w, 0.68, facecolor="white", edgecolor=INK, lw=1.3,
                                   hatch="//////" if str(orank).startswith("=") else None, zorder=4))
        ax.text(1.02, yc, Mod.SHORT_BY_NAME[b], fontsize=fs - 1.6, color=INK, va="center", ha="left")
        ax.text(1.48, yc, f"{rk}/{N}", fontsize=fs - 1.6, color=INK, va="center", ha="right", fontweight="bold" if not tie and k == 1 else "normal")
        if o != b:
            ax.text(1.53, yc, Mod.SHORT_BY_NAME[o], fontsize=fs - 1.6, color=MUTED, va="center", ha="left")
            ax.text(1.92, yc, f"\u2212{ok - k}" if ok != k else "same", fontsize=fs - 1.6, color=MUTED, va="center", ha="right")
    ax.set_xlim(0, 1.93); ax.set_ylim(-0.8, ymax + 0.8)
    ax.set_yticks([ymax - v for v in ys]); ax.set_yticklabels(labels, fontsize=fs, color=INK)
    for g, yh in heads:
        ax.text(0.0, ymax - yh, g, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=fs, color=INK, fontweight="bold")
    ax.text(1.02, ymax + 0.75, "best entry", fontsize=fs - 1.6, color=INK, ha="left"); ax.text(1.48, ymax + 0.75, "rank", fontsize=fs - 1.6, color=INK, ha="right")
    ax.text(1.53, ymax + 0.75, "one team", fontsize=fs - 1.6, color=MUTED, ha="left"); ax.text(1.92, ymax + 0.75, "places", fontsize=fs - 1.6, color=MUTED, ha="right")
    ax.set_xticks([0.0, 0.5, 1.0]); ax.set_xticklabels(["first", "middle", "last"], fontsize=fs - 0.5)
    ax.set_xlabel("finishing position had our entry been added (one cell per entry)", fontsize=8, color=MUTED)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 1); ax.spines["bottom"].set_color(MUTED); ax.tick_params(colors=MUTED, length=0)
    h = [Rectangle((0, 0), 1, 1, facecolor="#d9d8d2", label="published entry"),
         Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=MUTED, hatch="//////", label="tied (=)"),
         Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK, lw=1.3, label="one team, if lower")]
    h += [Rectangle((0, 0), 1, 1, facecolor=c, label=n) for _, n, c, _ in FAM]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.06), ncol=4, frameon=False, fontsize=fs - 0.5, handlelength=1.2)
    fig.savefig(os.path.join(H, "figs", fname), dpi=300); plt.close(fig)
    print(f"figs/{fname} written")


def bootstrap_forest(fname="bootstrap.png"):
    """Supporting Information Figure S5, from paper/tables/bootstrap_rows.csv (make_bootstrap.py): left, the best kriging/GP
    entry and the best entry of any other family relative to the original winner, with marginal 95% block-bootstrap
    intervals; right, their paired difference (filled: the interval excludes zero). Symmetric log axes, linear within 1%."""
    import re
    T = pd.read_csv(os.path.join(H, "tables", "bootstrap_rows.csv"))
    ci = lambda t: [float(x) for x in re.findall(r"[-+]?\d+\.?\d*", t)]
    INV = {v: k for k, v in Mod.SHORT_BY_NAME.items()}
    FM = {f: (c, mk) for f, _, c, mk in FAM}
    def grp(l):
        if l.startswith("KAUST1 1b"): return "First KAUST competition, 1b", l.split()[-1]
        if l.startswith("KAUST1 2a"): return "First KAUST competition, 2a", l.split()[-1]
        if l.startswith("KAUST2"): return "Second KAUST competition", l.replace("KAUST2 ", "")
        return "Real data and simulated MODIS", l
    ys, heads, labs, y, prev = [], [], [], 0.0, None
    for l in T.leaderboard:
        g, sl = grp(l)
        if g != prev:
            if prev is not None: y += 0.5
            heads.append((g, y)); y += 1; prev = g
        ys.append(y); labs.append(sl); y += 1
    LIM = (-45, 320)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 8.4), sharey=True, gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.08))
    def iv(ax, yy, est, lohi, c, mk, filled=True):
        lo, hi = lohi
        ax.plot([max(lo, LIM[0]), min(hi, LIM[1])], [yy, yy], color=c, lw=1.6, solid_capstyle="butt", zorder=2)
        for v in (lo, hi):  # end ticks, so that short intervals stay visible
            if LIM[0] <= v <= LIM[1]: ax.plot([v, v], [yy - 0.16, yy + 0.16], color=c, lw=1.1, zorder=2)
        if lo < LIM[0]: ax.annotate("", xy=(LIM[0], yy), xytext=(LIM[0] * 0.99, yy), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, mutation_scale=7))
        ax.scatter(min(max(est, LIM[0]), LIM[1]), yy, marker=mk, s=26, facecolor=c if filled else "white",
                   edgecolor="white" if filled else c, lw=0.5 if filled else 1.0, zorder=3)
    for yy, r in zip(ys, T.itertuples()):
        fo = FM[Mod.FAMILY_BY_NAME[INV[r.other]]]
        iv(a1, yy - 0.17, float(r.kgp_rel), ci(r.kgp_ci), *FM["Kriging & GPs"])
        iv(a1, yy + 0.17, float(r.other_rel), ci(r.other_ci), *fo)
        lo, hi = ci(r.paired_ci); res = hi < 0 or lo > 0
        iv(a2, yy, float(r.paired), (lo, hi), INK if res else MUTED, "o", filled=res)
        a2.text(1.03, yy, f"{r.kgp} \u00b7 {r.other}", transform=a2.get_yaxis_transform(), fontsize=6, color=INK, va="center")
    for ax, lab in ((a1, "relative to the original winner (%)"), (a2, "other family vs kriging / GP (%)")):
        ax.set_xscale("symlog", linthresh=1, linscale=0.6); ax.axvline(0, color=INK, lw=0.8, zorder=1); ax.set_xlim(*LIM)
        t = [-20, -5, -1, 0, 1, 5, 20, 100]
        ax.set_xticks(t); ax.set_xticklabels([("+" if v > 0 else "") + str(v).replace("-", "\u2212") for v in t], fontsize=6.6); ax.minorticks_off()
        ax.set_xlabel(lab + "\nsymmetric log scale: linear within \u00b11%", fontsize=7, color=MUTED)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.tick_params(length=0, colors=MUTED)
    a1.set_yticks(ys); a1.set_yticklabels(labs, fontsize=7, color=INK); a1.set_ylim(y - 0.3, -0.8)
    for g, yh in heads: a1.text(LIM[0] * 0.98, yh, g, fontsize=7, fontweight="bold", va="center", ha="left")
    a1.set_title("Our score relative to the original winner", fontsize=7.5, loc="left", color=INK)
    a2.set_title("Paired: other family relative to kriging / GP", fontsize=7.5, loc="left", color=INK)
    a2.text(1.03, -0.8, "kriging/GP \u00b7 other", transform=a2.get_yaxis_transform(), fontsize=6, color=MUTED, va="center")
    h = [plt.Line2D([], [], color=c, marker=mk, lw=1.6, ms=5, mec="white", label=n) for _, n, c, mk in FAM]
    h += [plt.Line2D([], [], color=INK, marker="o", lw=1.6, ms=5, mec="white", label="paired: excludes 0"),
          plt.Line2D([], [], color=MUTED, marker="o", mfc="white", lw=1.6, ms=5, label="paired: includes 0")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.6, bbox_to_anchor=(0.45, 0.0))
    fig.subplots_adjust(left=0.2, right=0.8, top=0.95, bottom=0.115)
    fig.savefig(os.path.join(H, "figs", fname), dpi=300); plt.close(fig)
    print(f"figs/{fname} written")


draw([b for b in boards if b[1] in MAIN], "leaderboards.png", (6.8, 3.9))
draw(boards, "leaderboards_all.png", (6.8, 8.1), grouped=True, fs=8.5)
finishing(boards, "finishing.png")
bootstrap_forest()

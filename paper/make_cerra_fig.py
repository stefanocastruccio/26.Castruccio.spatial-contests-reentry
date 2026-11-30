"""Figure 4: the CERRA precipitation pilot competition (Supporting Information Section S5), scored on the 983 test days of
2021-2025. Top: mean precipitation over the test days and, per land cell, the RMSE and CRPS of the diffusion model
relative to the best kriging (10 years of past fields, 2% of the cells observed). Bottom: the same ratios over all test
days against the length of the archive, for 2% and 0.5% of the cells observed, with the 95% intervals of the design's
primary bootstrap (test days resampled whole, paired). Reads only data/cerra_pilot/ (copied from the outputs of
explorations/cerra/confirmation/ by tools/cerra_pilot_inputs.py). Usage: python3 make_cerra_fig.py. Writes figs/cerra.png,
tables/cerra.tex (Supporting Information Tables S6-S8: RMSE and CRPS; Brier scores; zero-shot, all with the primary
intervals) and tables/cerra_days.tex (the same RMSE and CRPS ratios with the design's secondary block-bootstrap
intervals, in the repository only)."""
import json, os, re
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "data", "cerra_pilot")
INK, MUTED, GRID, DIFF = "#0b0b0b", "#52514e", "#e4e3df", "#eda100"
J = json.load(open(os.path.join(D, "scores_ext.json")))
JD = json.load(open(os.path.join(D, "scores_ext_days_qs.json")))  # primary intervals: "days" (paired day-level bootstrap)
G = np.load(os.path.join(D, "alps_grid.npz")); P = np.load(os.path.join(D, "percell_sparse2.npz"))
BORD = [np.array(r) for c in json.load(open(os.path.join(D, "alps_borders.json")))["countries"] for r in c["rings"]]
lat, lon, land = G["lat"], G["lon"], G["land"]
CITIES = {"Zurich": (8.54, 47.37), "Milan": (9.19, 45.46), "Venice": (12.33, 45.44), "Innsbruck": (11.39, 47.27)}
A = "A10"   # maps: 10 years of past fields, 2% of the cells observed


def ratio(task, arch, metric, key):
    """Ratio to the reference and its primary 95% interval (day-level paired bootstrap, score_ext_days.py)."""
    t = (JD[task]["Z"] if arch == "Z" else JD[task][arch])[metric][key]["days"]
    return (1.0, 1.0, 1.0) if t.startswith("reference") else tuple(float(x) for x in re.findall(r"[0-9.]+", t)[:3])


def field(v):
    F = np.full(land.size, np.nan); F[P["cells"]] = v; return F.reshape(land.shape)


def show(ax, F, title, cmap, norm):
    ax.set_facecolor("#e9e8e3")
    im = ax.pcolormesh(lon, lat, np.ma.masked_invalid(np.where(land, F, np.nan)), cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    for r in BORD: ax.plot(r[:, 0], r[:, 1], color="#3d3c39", lw=0.45)
    for n, (x, y) in CITIES.items():
        ax.plot(x, y, "o", ms=2.2, color="white", mec=INK, mew=0.5)
        ax.text(x + 0.08, y + 0.06, n, fontsize=5.6, color=INK, path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    ax.set_xlim(lon.min(), lon.max()); ax.set_ylim(lat.min(), lat.max()); ax.set_aspect(1 / np.cos(np.deg2rad(45.75)))
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(title, fontsize=7.5, color=INK, loc="left"); return im


fig = plt.figure(figsize=(6.8, 4.9))
gs = fig.add_gridspec(1, 3, wspace=0.05, left=0.02, right=0.98, top=0.97, bottom=0.64)
RAIN = LinearSegmentedColormap.from_list("rain", ["#f7f6f2", "#cfe3f5", "#8fbbe6", "#4a8ed4", "#2a62b0", "#1d3f8a", "#2b0f4a"])
RAT = LinearSegmentedColormap.from_list("ratio", ["#104281", "#5598e7", "#f0efec", "#e66767", "#a32b2a"])
rn = LogNorm(0.6, 1 / 0.6)
rr = np.sqrt(P[f"mse_diffusion_{A}"] / P[f"mse_skarchive_{A}"]); cc = P[f"crps_diffusion_{A}"] / P[f"crps_cgsk_{A}"]
imr = show(fig.add_subplot(gs[0, 0]), G["mean_rain"], f"(a) Mean rain, {int(G['n_test_days'])} test days", RAIN, Normalize(0, 16))
im = show(fig.add_subplot(gs[0, 1]), field(rr), f"(b) RMSE, diffusion / kriging: {100 * (rr < 1).mean():.0f}% < 1", RAT, rn)
show(fig.add_subplot(gs[0, 2]), field(cc), f"(c) CRPS, diffusion / kriging: {100 * (cc < 1).mean():.0f}% < 1", RAT, rn)
cb = fig.colorbar(imr, cax=fig.add_axes([0.04, 0.6, 0.29, 0.014]), orientation="horizontal", extend="max")
cb.set_label("mean daily precipitation (mm)", fontsize=6.6, color=MUTED, labelpad=1)
t = [0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.4, 1.6]
cb2 = fig.colorbar(im, cax=fig.add_axes([0.38, 0.6, 0.58, 0.014]), orientation="horizontal", extend="both", ticks=t)
cb2.ax.set_xticklabels([f"{v:g}" for v in t]); cb2.ax.minorticks_off()
cb2.set_label("diffusion / best kriging, per cell (blue: diffusion better)", fontsize=6.6, color=MUTED, labelpad=1)
for c in (cb, cb2): c.ax.tick_params(labelsize=6.2, colors=MUTED, length=0); c.outline.set_visible(False)

gb = fig.add_gridspec(1, 2, wspace=0.25, left=0.1, right=0.97, top=0.44, bottom=0.13)
X = {"A3": 3, "A10": 10, "A30": 30}
for j, (metric, lab) in enumerate((("RMSE", "(d) Mean (RMSE)"), ("CRPS", "(e) Predictive distribution (CRPS)"))):
    ax = fig.add_subplot(gb[0, j])
    for task, ls, off in (("sparse2", "-", -0.03), ("sparse05", "--", 0.03)):
        v = [ratio(task, a, metric, f"diffusion_{a}") for a in X]; xs = np.log(list(X.values())) + off
        ax.plot(xs, [r for r, _, _ in v], ls=ls, color=DIFF, lw=1.4)
        for x, (r, lo, hi) in zip(xs, v):
            ax.plot([x, x], [lo, hi], color=DIFF, lw=1.3, solid_capstyle="butt", zorder=2)   # 95% interval, capped
            for y in (lo, hi): ax.plot([x - 0.045, x + 0.045], [y, y], color=DIFF, lw=1.1, zorder=2)
            ax.scatter(x, r, marker="D", s=9, facecolor="white", edgecolor=DIFF, lw=0.8, zorder=3)  # hollow: the bar shows through
    ax.axhline(1, color=INK, lw=0.8); ax.set_xticks(np.log(list(X.values()))); ax.set_xticklabels(["3", "10", "30"], fontsize=6.6)
    ax.set_xlabel("years of past fields", fontsize=6.8, color=MUTED); ax.set_ylim(0.85, 1.05)
    ax.set_title(lab, fontsize=7.5, loc="left", color=INK); ax.tick_params(labelsize=6.6, colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, lw=0.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    if j == 0: ax.set_ylabel("diffusion / best kriging", fontsize=6.8, color=MUTED)
h = [plt.Line2D([], [], color=DIFF, marker="D", lw=1.4, ls="-", ms=3.2, mfc="white", mec=DIFF, label="diffusion, 2% of cells observed"),
     plt.Line2D([], [], color=DIFF, marker="D", lw=1.4, ls="--", ms=3.2, mfc="white", mec=DIFF, label="diffusion, 0.5% of cells observed")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=6.6, bbox_to_anchor=(0.53, 0.0), columnspacing=2.0, handlelength=4.5)
fig.savefig(os.path.join(H, "figs", "cerra.png"), dpi=300); plt.close(fig)
print("figs/cerra.png written")


# Supporting Information tables: ratios to the reference with the primary 95% intervals of the design (day-level paired
# bootstrap, scores_ext_days_qs.json, "days"; CRPS of the quantile methods by the quantile score). The repository-only
# table cerra_days.tex gives the RMSE and CRPS ratios with the secondary block-bootstrap intervals (scores_ext.json for
# the RMSE, scores_ext_qs.json for the CRPS).
def load(name):
    f = os.path.join(D, name); return json.load(open(f)) if os.path.exists(f) else None


JQ = load("scores_ext_qs.json")
if JQ is None:  # never fall back silently to the fair CRPS of the quantile methods
    raise SystemExit("make_cerra_fig.py: data/cerra_pilot/scores_ext_qs.json is required")
LAB = {"rk": "(i) Kriging, day alone", "skarchive": "(ii) Archive kriging", "eof": "(iii) EOF reconstruction",
       "logsk": "(iv) Log-scale archive kriging", "cgsk": "(v) Censored-Gaussian kriging", "tabicl_arch": "(vi) TabICL",
       "tabicl_archsk": "(vii) TabICL + kriging", "diffusion": "(viii) Diffusion"}
ZLAB = {"rkb_carpathians": "Kriging, Carpathian covariance", "rkb_pyrenees": "Kriging, Pyrenean covariance",
        "tabicl": "TabICL, day alone", "diffusion_carpathians_nosk": "Diffusion trained on the Carpathians",
        "diffusion_pyrenees_nosk": "Diffusion trained on the Pyrenees", "diffusion_A30_nosk": "Diffusion trained on the Alps (30 years)"}
ARCHS, TASKS = ("A3", "A10", "A30"), (("sparse2", "2\\%"), ("sparse05", "0.5\\%"))


def parse(t):
    """(ratio, lower, upper, resolved) from a stored result such as '1.049 [1.000, 1.101] ref better'. The stored limits
    have three decimals; whether the interval excludes one is the verdict the scoring script computed at full precision."""
    if t.startswith("reference"): return None
    v = tuple(float(x) for x in re.findall(r"[0-9.]+", t)[:3])
    if "beats ref" in t or "ref better" in t: res = True
    elif "not separated" in t: res = False
    else: raise ValueError(f"no verdict in {t!r}")
    return v + (res,)


def fmt(v):
    f = lambda x: f"{x:.3f}" if f"{x:.2f}" == "1.00" else f"{x:.2f}"
    t = f"{v[0]:.2f} [{f(v[1])}, {f(v[2])}]"; return rf"\textbf{{{t}}}" if v[3] else t


def entry(src, task, arch, metric, key, field="txt"):
    """Ratio, interval limits and verdict of one comparison. The ratio is printed from its exact value (score over the
    reference's score; the stored text has it to three decimals only), so it is not rounded twice."""
    M = (src[task]["Z"] if arch == "Z" else src[task][arch])[metric]; d = M.get(key)
    if not d or field not in d: return None
    v = parse(d[field])
    if v is None: return None
    if "ratio" in d: exact = d["ratio"]
    else:
        ref = [e for e in M.values() if e and str(e.get(field, "")).startswith("reference")]
        exact = d["score"] / ref[0]["score"] if len(ref) == 1 and "score" in d else None
    if exact is not None:
        assert abs(round(exact, 3) - v[0]) < 6e-4, (task, arch, metric, key, exact, v)
        v = (exact,) + v[1:]
    return v


def method_rows(src, metric, field="txt"):
    rows = []
    for m, lab in LAB.items():
        cells, ref = [], False
        for task, _ in TASKS:
            for a in ARCHS:
                key = m if m == "rk" else f"{m}_{a}"
                d = src[task][a][metric].get(key)
                if d and str(d.get(field, "")).startswith("reference"): cells.append("reference"); ref = True; continue
                v = entry(src, task, a, metric, key, field); cells.append(fmt(v) if v else "--")
        if any(c != "--" for c in cells): rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    return rows


HEAD = [r"\resizebox{\textwidth}{!}{\begin{tabular}{lllllll}\toprule",
        r" & \multicolumn{3}{c}{2\% observed} & \multicolumn{3}{c}{0.5\% observed} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Method & 3 years & 10 years & 30 years & 3 years & 10 years & 30 years \\ \midrule"]
NOTE = (r"Bold: the interval excludes one (decided at full precision, so a limit printed as 1.000 can be bold); a limit "
        r"that rounds to 1.00 is given to three decimals.")
L = [r"\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\caption{Precipitation pilot competition, all 983 test days of 2021--2025: RMSE and CRPS of every method relative to "
     r"the reference chosen on the 2020 validation days (RMSE: archive kriging (ii); CRPS: censored-Gaussian kriging (v)), by "
     r"the length of the archive (past fields), with the 95\% intervals of the design (test days resampled whole, method "
     r"and reference on the same resample). " + NOTE + r"}\label{tab:cerra}"] + HEAD
L += [r"\multicolumn{7}{l}{\emph{RMSE}} \\"] + method_rows(JD, "RMSE", "days") + [r"\midrule", r"\multicolumn{7}{l}{\emph{CRPS}} \\"] + method_rows(JD, "CRPS", "days")
L += [r"\bottomrule\end{tabular}}\end{table}", ""]
L += [r"\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
      r"\caption{Precipitation pilot competition: Brier scores for exceeding 10 and 25\,mm relative to the reference "
      r"(censored-Gaussian kriging (v)), as in Table~\ref{tab:cerra}. " + NOTE + r"}\label{tab:cerrabrier}"] + HEAD
L += [r"\multicolumn{7}{l}{\emph{Brier score, 10\,mm}} \\"] + method_rows(JD, "Brier>10", "days") + [r"\midrule", r"\multicolumn{7}{l}{\emph{Brier score, 25\,mm}} \\"] + method_rows(JD, "Brier>25", "days")
L += [r"\bottomrule\end{tabular}}\end{table}", ""]
# zero-shot
L += [r"\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
      r"\caption{Precipitation pilot competition, zero-shot: models that see no Alpine history, relative to kriging fitted to "
      r"the day's observations alone (i), with the intervals of Table~\ref{tab:cerra}; the last row is the same diffusion "
      r"model trained on the Alps' own 30 years, also without the input (ii). " + NOTE + r"}\label{tab:cerrazero}",
      r"\resizebox{\textwidth}{!}{\begin{tabular}{lllllllll}\toprule",
      r" & \multicolumn{4}{c}{2\% observed} & \multicolumn{4}{c}{0.5\% observed} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}",
      r"Method & RMSE & CRPS & Brier 10 & Brier 25 & RMSE & CRPS & Brier 10 & Brier 25 \\ \midrule"]
for key, lab in ZLAB.items():
    cells = []
    for task, _ in TASKS:
        for m in ("RMSE", "CRPS", "Brier>10", "Brier>25"):
            v = entry(JD, task, "Z", m, key, "days"); cells.append(fmt(v) if v else "--")
    L.append(f"{lab} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule\end{tabular}}\end{table}", ""]
# secondary intervals of the design (the 2019 pilot's block bootstrap): a separate file, kept in the repository only
D = [r"\begin{table}[!t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\caption{Precipitation pilot competition: the ratios of Supporting Information Table~S6 with the design's secondary "
     r"intervals (10 $k$-means blocks of cells per test day, 9{,}830 blocks, resampled with replacement; ratio to the "
     r"reference's fixed score; 10{,}000 resamples). " + NOTE + r"}\label{tab:cerradays}"] + HEAD
D += [r"\multicolumn{7}{l}{\emph{RMSE}} \\"] + method_rows(J, "RMSE") + [r"\midrule", r"\multicolumn{7}{l}{\emph{CRPS}} \\"] + method_rows(JQ, "CRPS")
D += [r"\bottomrule\end{tabular}}\end{table}"]
open(os.path.join(H, "tables", "cerra_days.tex"), "w").write("\n".join(D) + "\n")  # kept in the repository, not in the SI
print("tables/cerra_days.tex written")
open(os.path.join(H, "tables", "cerra.tex"), "w").write("\n".join(L).rstrip("\n") + "\n")
print("tables/cerra.tex written")

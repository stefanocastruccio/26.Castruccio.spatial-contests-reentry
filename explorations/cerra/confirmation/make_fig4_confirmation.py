"""Figure 4 remade for the confirmation test (DESIGN.md): the layout, colours and log-ratio scale of the paper's Figure 4
(paper/make_cerra_fig.py of the paper repository), with the confirmation test's period and scores. Top: mean precipitation
over the test days of 2021-2025 and, per land cell, the RMSE and CRPS of the conditional diffusion model relative to the
best kriging (10 years of past fields, 2% of the cells observed). Bottom: the same ratios over all test days against the
length of the archive (3, 10, 30 years), for 2% and 0.5% observed, with the 95% block-bootstrap intervals of the design.
Run only after scoring (it reads the test fields for panel a). Reads ext_test/out/scores_ext.json (score_ext.py) and
ext_test/out/fig_day/percell_sparse2.npz (percell.py); static map inputs in figs/static/ (lat/lon/land of the 74 x 117
Alpine crop, the same crop as the pilot, checked against the data; Natural Earth 10 m borders, public domain).
usage: python3 make_fig4_confirmation.py    writes figs/fig4_confirmation.png"""
import json, os, re, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

H = os.path.dirname(os.path.abspath(__file__)); EXT = os.path.join(H, "ext_test"); OUT = os.path.join(EXT, "out")
sys.path.insert(0, EXT)
from common_ext import setup  # test days = all days of 2021-2025 with land-mean precipitation > 2 mm

INK, MUTED, GRID, DIFF = "#0b0b0b", "#52514e", "#e4e3df", "#eda100"
J = json.load(open(os.path.join(OUT, "scores_ext.json")))
P = np.load(os.path.join(OUT, "fig_day", "percell_sparse2.npz"))
G = np.load(os.path.join(H, "figs", "static", "alps_latlon.npz"))
BORD = [np.array(r) for c in json.load(open(os.path.join(H, "figs", "static", "alps_borders.json")))["countries"] for r in c["rings"]]
lat, lon, land = G["lat"], G["lon"], G["land"]
D, tr, vd, td, cells = setup()
assert (np.asarray(D["land"]).astype(bool) == land.astype(bool)).all(), "land mask differs from the pilot's crop"
MEAN = D["tp"][td].mean(0); NTD = len(td)
YRS = f"{D['dates'][td[0]][:4]}-{D['dates'][td[-1]][:4]}"
CITIES = {"Zurich": (8.54, 47.37), "Milan": (9.19, 45.46), "Venice": (12.33, 45.44), "Innsbruck": (11.39, 47.27)}
A = "A10"


def ratio(task, arch, metric, key):
    t = (J[task]["Z"] if arch == "Z" else J[task][arch])[metric][key]["txt"]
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
imr = show(fig.add_subplot(gs[0, 0]), MEAN, f"(a) Mean rain, {NTD} test days {YRS}", RAIN, Normalize(0, 16))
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
allv = []
for j, (metric, lab) in enumerate((("RMSE", "(d) Mean (RMSE)"), ("CRPS", "(e) Predictive distribution (CRPS)"))):
    ax = fig.add_subplot(gb[0, j])
    for task, ls, off in (("sparse2", "-", -0.03), ("sparse05", "--", 0.03)):
        v = [ratio(task, a, metric, f"diffusion_{a}") for a in X]; xs = np.log(list(X.values())) + off; allv += [x for r in v for x in r]
        ax.plot(xs, [r for r, _, _ in v], ls=ls, color=DIFF, lw=1.4)
        for x, (r, lo, hi) in zip(xs, v):
            ax.plot([x, x], [lo, hi], color=DIFF, lw=1.0); ax.scatter(x, r, marker="D", s=22, color=DIFF, edgecolor="white", lw=0.5, zorder=3)
    ax.axhline(1, color=INK, lw=0.8); ax.set_xticks(np.log(list(X.values()))); ax.set_xticklabels(["3", "10", "30"], fontsize=6.6)
    ax.set_xlabel("years of past fields", fontsize=6.8, color=MUTED)
    ax.set_title(lab, fontsize=7.5, loc="left", color=INK); ax.tick_params(labelsize=6.6, colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, lw=0.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    if j == 0: ax.set_ylabel("diffusion / best kriging", fontsize=6.8, color=MUTED)
lo, hi = min(0.8, min(allv) - 0.02), max(1.1, max(allv) + 0.02)   # the pilot's range unless the new values fall outside it
for ax in fig.axes[-2:]: ax.set_ylim(lo, hi)
h = [plt.Line2D([], [], color=DIFF, marker="D", lw=1.4, ls="-", ms=4.5, mec="white", label="diffusion, 2% of cells observed"),
     plt.Line2D([], [], color=DIFF, marker="D", lw=1.4, ls="--", ms=4.5, mec="white", label="diffusion, 0.5% of cells observed")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=6.6, bbox_to_anchor=(0.53, 0.0), columnspacing=2.0, handlelength=4.5)
os.makedirs(os.path.join(H, "figs"), exist_ok=True)
fig.savefig(os.path.join(H, "figs", "fig4_confirmation.png"), dpi=300); plt.close(fig)
print(f"figs/fig4_confirmation.png written ({NTD} test days, {YRS}; y range {lo:.2f}-{hi:.2f})")

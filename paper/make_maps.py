"""Map figures for the competition datasets: what the teams were given, the withheld truth, and the predictions of
selected 2026 entrants. Usage: python3 make_maps.py [RESULTS_DIR]  (default ../results2; needs the per-fold caches).
Writes figs/modis_maps.png and figs/sic2004e_maps.png."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm

H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "data")
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "..", "results2")
from predictions_check import require; require(R, "make_maps.py")
OUT = os.path.join(H, "figs")
INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
# one-hue sequential ramp (light -> dark blue) and a blue <-> gray <-> red diverging ramp for errors
SEQ = LinearSegmentedColormap.from_list("seq", ["#e8f1fd", "#9ec5f4", "#5598e7", "#256abf", "#104281", "#0a2a52"])
SEQ.set_bad("#ffffff")
DIV = LinearSegmentedColormap.from_list("div", ["#104281", "#5598e7", "#f0efec", "#e66767", "#a32b2a"])
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": "white"})


def pred(ds, model):
    f = os.path.join(R, ds, "cache", f"{model}__holdout_0_0.csv")
    p = pd.read_csv(f, usecols=["idx", "obs", "pred"]).set_index("idx")
    return p, float(np.sqrt(((p.obs - p.pred) ** 2).mean())), float((p.obs - p.pred).abs().mean())


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for s in ax.spines.values(): s.set_color("#c3c2b7"); s.set_linewidth(0.5)


import yaml
PROTO = yaml.safe_load(open(os.path.join(H, "..", "protocol.yaml")))
BY_NAME = {e["name"]: e for e in PROTO["entrants"]}
FAMILIES = ["Kriging & GPs", "Tree-based", "Neural networks", "Generative", "Graph NNs", "Foundation models"]


def family_best(ds, metric):
    """Best entry of each family (lowest test score; baselines left out), ordered from best to worst."""
    m = pd.read_csv(os.path.join(R, ds, "metrics.csv")); m = m[m.scheme == "holdout"]
    out = []
    for fam in FAMILIES:
        rows = [(r[f"{metric}_mean"], BY_NAME[r.model]) for _, r in m.iterrows() if r.model in BY_NAME and BY_NAME[r.model]["family"] == fam]
        if rows:
            sc, e = min(rows, key=lambda t: t[0]); out.append((e["class"], e["display"], fam))
    return sorted(out, key=lambda t: pred(ds, t[0])[1 if metric == "RMSE" else 2])


def errbar(fig, im, axes, label):
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.01, extend="both"); cb.set_label(label, color=MUTED)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7)


def valbar(fig, im, axes, label):
    """Horizontal color bar under the two data panels; returns its axes so the group can be boxed."""
    cb = fig.colorbar(im, ax=list(axes), shrink=0.9, pad=0.02, location="bottom", aspect=30); cb.set_label(label, color=MUTED, fontsize=7)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5)
    return cb.ax


def box_group(fig, axes, pad=0.006):
    """Freeze the layout and draw a frame around the data panels and their color bar."""
    fig.draw_without_rendering()
    if fig.get_layout_engine() is not None: fig.set_layout_engine("none")
    r = fig.canvas.get_renderer()
    bb = [a.get_tightbbox(r).transformed(fig.transFigure.inverted()) for a in axes]
    x0, y0 = min(b.x0 for b in bb) - pad, min(b.y0 for b in bb) - pad
    x1, y1 = max(b.x1 for b in bb) + pad, max(b.y1 for b in bb) + pad
    x0, y0, x1, y1 = max(x0, 0.002), max(y0, 0.002), min(x1, 0.998), min(y1, 0.998)  # keep the frame inside the figure
    from matplotlib.patches import FancyBboxPatch
    fig.add_artist(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.008",
                                  transform=fig.transFigure, fill=False, edgecolor=MUTED, lw=0.7))


DIV.set_bad("#c9c8c3")  # locations that are not scored
# data scales distinct from the blue-white-red error scale: inferno for temperature, viridis for other values
TEMP = plt.get_cmap("inferno").copy(); TEMP.set_bad("#ffffff")
VAL = plt.get_cmap("viridis").copy(); VAL.set_bad("#ffffff")

# ---------------- MODIS (Heaton et al. 2019): gap filling ----------------
h = pd.read_csv(os.path.join(D, "heaton", "all_sat_temps.csv"))
lon, lat = np.sort(h.Lon.unique()), np.sort(h.Lat.unique())
h["i"], h["j"] = np.searchsorted(lat, h.Lat), np.searchsorted(lon, h.Lon)
d = h.dropna(subset=["TrueTemp"]).reset_index(drop=True)


def grid(vals):
    g = np.full((len(lat), len(lon)), np.nan); g[d.i.to_numpy()[vals.index], d.j.to_numpy()[vals.index]] = vals.to_numpy(); return g


train, truth = d.MaskTemp.dropna(), d.TrueTemp
test_truth = truth[d.MaskTemp.isna()]
vmin, vmax = np.nanpercentile(truth, [1, 99]); ext = [lon[0], lon[-1], lat[0], lat[-1]]
fig, axs = plt.subplots(2, 4, figsize=(7.2, 2.75), constrained_layout=True)
for ax, (t, v) in zip(axs.flat[:2], [("Data given to the teams", train), ("Truth at the withheld pixels", test_truth)]):
    im = ax.imshow(grid(v), origin="lower", extent=ext, cmap=TEMP, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(t, fontsize=7.5, pad=3); clean(ax)
cbax = valbar(fig, im, axs.flat[:2], "temperature (°C)")
for ax, (m, lab, fam) in zip(axs.flat[2:], family_best("heaton", "RMSE")):
    p, rmse, _ = pred("heaton", m)
    im2 = ax.imshow(grid(p.pred - p.obs), origin="lower", extent=ext, cmap=DIV, vmin=-3, vmax=3, interpolation="nearest")
    ax.set_title(f"{lab}, RMSE {rmse:.2f}", fontsize=7.5, pad=3); clean(ax)
for ax in axs.flat[2 + len(family_best("heaton", "RMSE")):]: ax.axis("off")
errbar(fig, im2, axs[:, 2:], "prediction $-$ truth (°C)")
box_group(fig, [axs.flat[0], axs.flat[1], cbax])
fig.savefig(os.path.join(OUT, "modis_maps.png"), dpi=300); plt.close(fig)

# ---------------- SIC2004 emergency scenario: a simulated release ----------------
s = pd.concat([pd.read_csv(os.path.join(D, "sic2004", "sic_val.csv")).assign(split="train"),
               pd.read_csv(os.path.join(D, "sic2004", "sic_test.csv")).assign(split="test")], ignore_index=True)
s["x"], s["y"] = s.x / 1000, s.y / 1000
tr, te = s[s.split == "train"], s[s.split == "test"]
norm = LogNorm(vmin=60, vmax=1500)
# one row of eight equal panels; color bars in a thin second row: data under panels 1-2, error under panels 3-8
fig = plt.figure(figsize=(7.2, 3.0))
gs = fig.add_gridspec(2, 8, height_ratios=[1, 0.045], left=0.012, right=0.988, top=0.87, bottom=0.17, wspace=0.06, hspace=0.12)
axs = [fig.add_subplot(gs[0, c]) for c in range(8)]
for ax, (t, pts, v) in zip(axs[:2], [("200 stations\ngiven", tr, tr.joker), ("808 withheld\n(truth)", te, te.joker)]):
    o = np.argsort(v.to_numpy())
    sc = ax.scatter(pts.x.to_numpy()[o], pts.y.to_numpy()[o], c=np.clip(v.to_numpy()[o], 60, None), s=2.5, lw=0, cmap=VAL, norm=norm)
    ax.set_title(t, fontsize=7.5, pad=3); clean(ax)
best = family_best("sic2004e", "MAE")
for ax, (m, lab, fam) in zip(axs[2:], best):
    p, _, mae = pred("sic2004e", m); e = (p.pred - p.obs).to_numpy(); xy = s.loc[p.index]
    o = np.argsort(np.abs(e))
    er = ax.scatter(xy.x.to_numpy()[o], xy.y.to_numpy()[o], c=e[o], s=2.5, lw=0, cmap=DIV, norm=TwoSlopeNorm(0, -50, 50))
    ax.set_title(f"{lab}\nMAE {mae:.1f}", fontsize=7.5, pad=3); clean(ax)
for ax in axs[2 + len(best):]: ax.axis("off")
cax1, cax2 = fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:8])
cb = fig.colorbar(sc, cax=cax1, orientation="horizontal"); cb.set_label("dose rate (nSv/h, log)", color=MUTED, fontsize=7)
cb2 = fig.colorbar(er, cax=cax2, orientation="horizontal", extend="both"); cb2.set_label("prediction $-$ truth (nSv/h)", color=MUTED, fontsize=7)
for c in (cb, cb2): c.outline.set_visible(False); c.ax.tick_params(labelsize=6.5)
box_group(fig, [axs[0], axs[1], cax1], pad=0.004)
fig.savefig(os.path.join(OUT, "sic2004e_maps.png"), dpi=300); plt.close(fig)

print("maps written")

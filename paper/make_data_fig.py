"""Figure of the real competition data (no results): SIC97, SIC2004 (routine and emergency) and MODIS.

usage: cd paper && python3 make_data_fig.py   ->  figs/data_maps.png

Swiss border: Natural Earth 1:10m admin-0 (public domain), stored in ../data/borders/CHE_naturalearth10m.json, projected
to the Swiss grid LV03 (EPSG:21781, km). The SIC97 coordinates are LV03 km shifted by (485, 74) km: the shift that puts
the most stations inside the border (464 of 467; the other three lie on it at this border resolution), unique to within
0.5 km. The SIC2004 coordinates are plotted as released (meters); they fill a rectangle, so no border is drawn.
"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from pyproj import Transformer

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "data")
SHIFT97 = (485.0, 74.0)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8})


def swiss_border():
    g = json.load(open(os.path.join(D, "borders", "CHE_naturalearth10m.json")))["geometry"]["coordinates"][0]
    lon, lat = np.array(g).T
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:21781", always_xy=True).transform(lon, lat)
    return np.asarray(x) / 1000 - SHIFT97[0], np.asarray(y) / 1000 - SHIFT97[1]


def stations(ax, tr, te, col, cmap, norm, title, unit, s=(6, 22)):
    ax.scatter(te.x, te.y, c=te[col], cmap=cmap, norm=norm, s=s[0], lw=0, label="test")
    sc = ax.scatter(tr.x, tr.y, c=tr[col], cmap=cmap, norm=norm, s=s[1], edgecolors="k", lw=0.5, label="training")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    cb = plt.colorbar(sc, ax=ax, shrink=0.8, pad=0.02); cb.set_label(unit)
    return sc


def main():
    fig = plt.figure(figsize=(7.2, 6.6))
    top = fig.add_gridspec(1, 3, width_ratios=[1.9, 0.8, 0.8], left=0.02, right=0.98, top=0.97, bottom=0.55, wspace=0.25)
    bot = fig.add_gridspec(1, 2, left=0.07, right=0.98, top=0.47, bottom=0.07, wspace=0.12)

    # SIC97: daily rainfall (1/10 mm -> mm)
    a = pd.read_csv(os.path.join(D, "classic", "sic97_train.csv")); b = pd.read_csv(os.path.join(D, "classic", "sic97_test.csv"))
    for d in (a, b): d["mm"] = d.rain / 10
    ax = fig.add_subplot(top[0]); bx, by = swiss_border()
    ax.plot(bx, by, color="0.4", lw=0.7)
    norm = plt.Normalize(0, max(a.mm.max(), b.mm.max()))
    stations(ax, a, b, "mm", "YlGnBu", norm, "(a) SIC97: daily rainfall", "rainfall (mm)")
    for sp in ax.spines.values(): sp.set_visible(False)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=7, frameon=False, handletextpad=0.2)
    for h in leg.legend_handles: h.set_facecolor("0.6")

    # SIC2004: gamma dose rate on the test day, routine and emergency
    v = pd.read_csv(os.path.join(D, "sic2004", "sic_val.csv")); t = pd.read_csv(os.path.join(D, "sic2004", "sic_test.csv"))
    ax = fig.add_subplot(top[1])
    lo, hi = np.percentile(pd.concat([v.dayx, t.dayx]), [1, 99])
    stations(ax, v, t, "dayx", "viridis", plt.Normalize(lo, hi), "(b) SIC2004 routine", "dose rate (nSv/h)", s=(3, 11))
    ax = fig.add_subplot(top[2])
    stations(ax, v, t, "joker", "viridis", LogNorm(50, max(v.joker.max(), t.joker.max())), "(c) SIC2004 emergency", "dose rate (nSv/h)", s=(3, 11))

    # MODIS: released (training) pixels and withheld (test) pixels
    m = pd.read_csv(os.path.join(D, "heaton", "all_sat_temps.csv"))
    lons, lats = np.sort(m.Lon.unique()), np.sort(m.Lat.unique())
    ix, iy = np.searchsorted(lons, m.Lon), np.searchsorted(lats, m.Lat)
    def img(col):
        z = np.full((len(lats), len(lons)), np.nan); z[iy, ix] = m[col]; return z
    train = img("MaskTemp"); test = img("TrueTemp"); test[~np.isnan(train)] = np.nan
    lo, hi = np.nanpercentile(img("TrueTemp"), [0.5, 99.5]); ext = [lons[0], lons[-1], lats[0], lats[-1]]
    for k, (z, title) in enumerate([(train, "(d) MODIS: training pixels"), (test, "(e) MODIS: test pixels (cloud gaps)")]):
        ax = fig.add_subplot(bot[k])
        ax.set_facecolor("0.92")
        im = ax.imshow(z, origin="lower", extent=ext, cmap="inferno", vmin=lo, vmax=hi, interpolation="nearest", aspect="auto")
        ax.set_title(title); ax.set_xlabel("longitude"); ax.set_ylabel("latitude" if k == 0 else "")
        if k: ax.set_yticklabels([])
    cb = fig.colorbar(im, ax=fig.axes[-2:], shrink=0.85, pad=0.02); cb.set_label("temperature ($^\\circ$C)")
    fig.savefig(os.path.join(H, "figs", "data_maps.png"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()

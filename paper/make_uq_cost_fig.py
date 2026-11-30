"""Supporting Information Figure S7: calibration against computing time on MODIS. Each tuned 2026 predictor is a point: the distance of its PIT
from the uniform (calibration score) against the wall-clock time to fit and predict in the uniform 16-core timing runs
(results_timing/heaton/timing.csv). Color = family.

usage: cd paper && python3 make_uq_cost_fig.py   ->  figs/uq_cost_modis.png
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, ".."))
import verify_claims as V

DS = "heaton"
FAM_COL = {"Kriging & GPs": "#2a6fdb", "Tree-based": "#2e9e5b", "Neural networks": "#d4772c",
           "Generative": "#a23fb5", "Foundation models": "#c23b4a", "Graph NNs": "#6b6b6b"}



import numpy as np, pandas as pd
MEASURE = os.environ.get("MEASURE", "pit")  # "all": average coverage error over the central 10%..90% intervals; "90": 90% only
CAL = os.path.join(H, "..", "results_best", DS, "calibration.csv")


def pit_values(Q, y):
    """PIT from 19 quantiles: predictive CDF linear between the quantiles; beyond the 5% and 95% quantiles, linear tails
    with the outermost quantile spacing, clipped to [0, 1]."""
    lv = np.arange(1, 20) * 0.05; out = np.empty(len(y))
    for i in range(len(y)):
        q, v = Q[i], y[i]
        if v < q[0]: out[i] = max(0.0, 0.05 - 0.05 * (q[0] - v) / max(q[1] - q[0], 1e-9))
        elif v > q[-1]: out[i] = min(1.0, 0.95 + 0.05 * (v - q[-1]) / max(q[-1] - q[-2], 1e-9))
        else: out[i] = np.interp(v, q, lv)
    return out


NORTH = 36.3  # latitude above which the test pixels form the hot northern gap (55% of the test pixels)


def calibration_table(pred_root):
    """Coverage of the central 10%,...,90% intervals from the 19 stored quantiles of each entrant (test pixels), and
    the mean error (prediction minus truth) and 90% coverage over the northern gap (latitude above NORTH)."""
    sys.path.insert(0, os.path.join(H, "..")); import models as Mod
    Mod.set_dataset(DS); lat = Mod.load(DS)[0]["lat"]
    out = []
    for c, _ in V.table("blind", DS):
        f = os.path.join(pred_root, "results_best", DS, "cache", f"{c}__holdout_0_0.csv")
        if not os.path.exists(f): continue
        d = pd.read_csv(f); qc = [f"q{5 * k:02d}" for k in range(1, 20)]
        if d[qc].isna().all().all(): continue
        Q = np.sort(d[qc].to_numpy(), axis=1); y = d.obs.to_numpy(); n = lat.loc[d.idx].to_numpy() > NORTH
        cov = [float(np.mean((y >= Q[:, 8 - k]) & (y <= Q[:, 10 + k]))) for k in range(9)]  # 10%,...,90%
        u = np.sort(pit_values(Q, y)); g = np.linspace(0, 1, 1001)
        F = np.searchsorted(u, g, side="right") / len(u)
        out.append(dict(model=c, pit_mean=float(u.mean()), pit_w1=100 * float(np.trapezoid(np.abs(F - g), g)),
                        **{f"cov{10 * (k + 1)}": cov[k] for k in range(9)},
                        mean_cov_error=100 * float(np.mean(np.array(cov) - np.arange(1, 10) / 10)),
                        pit_below_q05=float(np.mean(y < Q[:, 0])), pit_above_q95=float(np.mean(y > Q[:, -1])),
                        pit_atoms=float(np.mean((u == 0) | (u == 1))),
                        north_share=float(n.mean()), north_bias=float(np.mean(d.pred.to_numpy()[n] - y[n])),
                        north_cov90=float(np.mean((y[n] >= Q[n, 0]) & (y[n] <= Q[n, -1])))))
    if not out:  # no per-pixel predictions under pred_root: keep the committed table
        print(f"make_uq_cost_fig.py: no predictions under {pred_root}/results_best/{DS}/cache (run make best after unpacking the "
              "release); calibration table left unchanged"); return
    pd.DataFrame(out).to_csv(CAL, index=False)


if len(sys.argv) > 1: calibration_table(os.path.abspath(sys.argv[1]))  # PRED dir with the per-pixel predictions
cal = pd.read_csv(CAL).set_index("model") if os.path.exists(CAL) else None
TIMING = pd.read_csv(os.path.join(H, "..", "results_timing", DS, "timing.csv")).set_index("model")
rows = []
for c, rmse in V.table("blind", DS):
    if V.fam(c) == "Baselines": continue
    if c not in TIMING.index: continue
    secs = float(TIMING.loc[c, "secs"])  # uniform hardware: one 16-core CPU node type for every entrant
    if MEASURE in ("all", "pit"):
        if cal is None or c not in cal.index: continue
        x = float(cal.loc[c, "mean_cov_error" if MEASURE == "all" else "pit_w1"])
    else:
        try: x = V.cov("blind", DS, c) - 90
        except Exception: continue
    rows.append(dict(c=c, fam=V.fam(c), lab=V.disp(c), rmse=rmse, x=x, y=secs / 60))
best = {}
for r in rows:
    if r["fam"] not in best or r["rmse"] < best[r["fam"]]["rmse"]: best[r["fam"]] = r

LETTER = {"Kriging & GPs": "K", "Tree-based": "T", "Neural networks": "N", "Generative": "G", "Foundation models": "F", "Graph NNs": "R"}
plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.axvline(0, color="0.6", lw=0.8, zorder=0)
for r in rows:
    b = r in best.values()
    ax.text(r["x"], r["y"], LETTER[r["fam"]], ha="center", va="center", fontsize=9 if b else 7.5,
            fontweight="bold" if b else "normal", color="#111111" if b else "#6e6e6e", zorder=3)
ax.set_yscale("log")
ax.set_xlabel({"all": "average coverage error of the 10%,...,90% intervals (percentage points; 0 = calibrated)",
               "pit": "distance of the PIT from uniform ($\\times 100$; 0 = calibrated)",
               "90": "coverage of the 90% intervals $-$ 90 (percentage points; 0 = calibrated)"}[MEASURE])
ax.set_ylabel("time to fit and predict (minutes, log scale)")
xs, ys = [r["x"] for r in rows], [r["y"] for r in rows]
ax.set_xlim(*((0, max(xs) * 1.08) if MEASURE == "pit" else (min(xs) - 3, 6))); ax.set_ylim(min(ys) / 1.6, max(ys) * 9)  # headroom for the key
NAMES = {"Kriging & GPs": "kriging and GP", "Tree-based": "tree-based", "Neural networks": "neural networks",
         "Generative": "generative", "Foundation models": "foundation models", "Graph NNs": "graph networks"}
key = "\n".join(f"{LETTER[f]}  {NAMES[f]}" for f in LETTER if any(r["fam"] == f for r in rows))
ax.text(0.015, 0.985, key, transform=ax.transAxes, ha="left", va="top", fontsize=6.8, color="#333333", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75", lw=0.6))
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(H, "figs", os.environ.get("OUT", "uq_cost_modis.png")), dpi=300)
print(len(rows), "entrants plotted")
print("bold (best of each family by test RMSE):", "; ".join(f"{LETTER[r['fam']]} {r['lab']} ({r['rmse']:.2f})" for r in sorted(best.values(), key=lambda r: r["rmse"])))

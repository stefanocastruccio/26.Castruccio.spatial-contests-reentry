"""per-cell aggregate scores (sparse2, A10/A30) from the stored ext_test predictions: n days withheld, mean squared
error of the stored point predictions (archive SK, diffusion) and mean fair CRPS of the stored members (cgsk, diffusion),
exactly as score_ext.py; checked against scores_ext.json before saving. usage: percell.py"""
import json, numpy as np
from common_ext import setup, masks, OUT
from probscore_lib import crps
D, tr, vd, td, cells = setup(); task = "sparse2"; nc = len(cells)
y = np.load(f"{OUT}/truth_{task}.npy", allow_pickle=True)
W = [np.flatnonzero(masks(D, d, task).ravel()[cells]) for d in td]
n = np.zeros(nc)
for w in W: n[w] += 1
out = dict(cells=cells, n=n.astype(int), task=task, n_days=len(td))
S = json.load(open(f"{OUT}/scores_ext.json"))[task]; rel = {}
for a in ("A10", "A30"):
    for k in (f"skarchive_{a}", f"diffusion_{a}"):
        P = np.load(f"{OUT}/pred_{k}_{task}.npy", allow_pickle=True); s = np.zeros(nc)
        for i, w in enumerate(W): s[w] += (np.asarray(P[i], float) - np.asarray(y[i], float)) ** 2
        out[f"mse_{k}"] = s / np.maximum(n, 1)
        tot = np.sqrt((n * out[f"mse_{k}"]).sum() / n.sum()); ref = S[a]["RMSE"][k]["score"]; rel[f"RMSE {k}"] = (tot, ref, abs(tot / ref - 1))
    for k in (f"cgsk_{a}", f"diffusion_{a}"):
        M = np.load(f"{OUT}/members_{k}_{task}.npy", allow_pickle=True); s = np.zeros(nc)
        for i, w in enumerate(W): s[w] += crps(np.asarray(M[i], float), np.asarray(y[i], float))
        out[f"crps_{k}"] = s / np.maximum(n, 1)
        tot = (n * out[f"crps_{k}"]).sum() / n.sum(); ref = S[a]["CRPS"][k]["score"]; rel[f"CRPS {k}"] = (tot, ref, abs(tot / ref - 1))
for k, v in rel.items(): print(k, "%.6f %.6f rel %.2e" % v)
mx = max(v[2] for v in rel.values()); print("max rel", mx, "cells with n=0:", int((n == 0).sum()), "n range", int(n.min()), int(n.max()))
if mx <= 1e-6: np.savez_compressed(f"{OUT}/fig_day/percell_sparse2.npz", **out); print("saved")

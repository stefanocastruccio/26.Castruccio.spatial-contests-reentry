"""The leaderboards of the block bootstrap (make_bootstrap.py, make_bootblocks_all.py): label, dataset key, metric and
the original winner's published score."""
import os, sys
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "data")
sys.path.insert(0, os.path.join(H, "..")); sys.path.insert(0, H)
import models as Mod
from make_tables_data import HEATON

e97 = pd.read_csv(os.path.join(D, "sic97", "entries.csv")); e97 = e97[e97.when == 1997]
e04 = pd.read_csv(os.path.join(D, "sic2004", "table4_results.csv"))
l1, l3 = (pd.read_csv(os.path.join(D, "kaust", f"leaderboard_{k}.csv")) for k in ("1a", "3a"))
B = [("SIC97", "sic97", "rmse", e97.RMSE.min()), ("SIC2004 routine", "sic2004", "mae", e04.MAE1.min()),
     ("SIC2004 emergency", "sic2004e", "mae", e04.MAE2.min()), ("MODIS", "heaton", "rmse", min(h[2] for h in HEATON))]
B += [(f"KAUST2 {k[:2]}-{k[2]}", f"kaust{k}", "rmse", l1[k].min()) for k in ("1a1", "1a2")]
B += [(f"KAUST2 {k[:2]}-{k[2]} $Z_{k[4]}$", f"kaust{k}", "rmse", l3[k].min()) for k in ("3a1z1", "3a1z2", "3a2z1", "3a2z2")]
l2a, l1b = (pd.read_csv(os.path.join(D, "kaust2021", f"leaderboard_{k}.csv")) for k in ("2a", "1b"))
B += [(f"KAUST1 2a NG{i}", f"kaust21ng{i}", "rmse", l2a[f"dataset0{i}"].min()) for i in (1, 2)]
B += [(f"KAUST1 1b G{i}", f"kaust21g{i:02d}", "rmse", l1b[f"dataset{i:02d}"].min()) for i in Mod.K1B]
B += [("MODIS simulated", "heatonsim", "rmse", pd.read_csv(os.path.join(D, "heaton_sim", "leaderboard.csv")).RMSE.min())]  # last: earlier rows keep their random draws

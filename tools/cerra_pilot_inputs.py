"""Copy the small inputs of Figure 4 and Supporting Information Tables S6-S8 (the CERRA precipitation pilot) into
data/cerra_pilot/ from the final run on 2021-2025 (explorations/cerra/confirmation/, the results the paper reports):
  scores_ext_days_qs.json  scores and ratios with the design's primary intervals (field "days": paired bootstrap of whole
                           test days) and CRPS of the quantile methods by the quantile score
  scores_ext.json, scores_ext_qs.json   the same with the design's secondary block-bootstrap intervals (fair and
                           quantile-score CRPS)
  percell_sparse2.npz      per-cell RMSE and CRPS, task sparse2
  alps_grid.npz            latitude, longitude and land mask of the 74 x 117 Alpine crop, mean precipitation over the 983
                           test days and their number (written by the run from the CERRA-Land fields)
The Natural Earth borders (alps_borders.json, the same crop) are committed and not rewritten.
usage: python3 tools/cerra_pilot_inputs.py"""
import os, shutil
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "explorations", "cerra", "confirmation"); OUT = os.path.join(ROOT, "data", "cerra_pilot")
for f in ("scores_ext_days_qs.json", "scores_ext.json", "scores_ext_qs.json"):
    shutil.copy(os.path.join(SRC, "ext_test", "out", f), OUT)
shutil.copy(os.path.join(SRC, "ext_test", "out", "fig_day", "percell_sparse2.npz"), OUT)
shutil.copy(os.path.join(SRC, "alps_grid.npz"), OUT)
g = np.load(os.path.join(OUT, "alps_grid.npz"))
assert int(g["land"].sum()) == 7670 and int(g["n_test_days"]) == 983
print("written:", sorted(os.listdir(OUT)))

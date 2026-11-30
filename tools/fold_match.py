"""Which inner-fold design best reproduces the test geometry? Uses locations only (no values): for each design, the
distribution of distances from held-out points to the nearest remaining point, compared (Wasserstein-1, relative) with the
distribution of distances from test points to the nearest training point."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "."); import models as M, tune as T
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
ROWS = []
def nn(a, b): return cKDTree(b).query(a, k=1)[0]
import yaml
# every leaderboard of the paper (protocol.yaml), or those given as arguments; usage: python3 tools/fold_match.py [key ...]
KEYS = sys.argv[1:] or [b["dataset"] for b in yaml.safe_load(open("protocol.yaml"))["leaderboards"]]
for ds in KEYS:
    M.set_dataset(ds); d, _ = M.load(ds); tr = d[d.split == "train"].reset_index(drop=True); te = d[d.split == "test"]
    C, C0 = M.xy(tr), M.xy(te); target = nn(C0, C)
    designs = {"random": list(KFold(5, shuffle=True, random_state=0).split(C)),
               "k-means blocks": [(np.where(l != k)[0], np.where(l == k)[0]) for l in [KMeans(5, n_init=10, random_state=0).fit_predict(C)] for k in range(5)]}
    if ds in ("heaton", "heatonsim"): designs["cloud-mask"] = T.cloud_folds(tr, 0)
    out = {}
    for name, F in designs.items():
        dist = np.concatenate([nn(C[b], C[a]) for a, b in F])
        out[name] = wasserstein_distance(dist, target) / np.mean(target)
    best = min(out, key=out.get)
    print(f"{ds:11s} test median nn-dist {np.median(target):.3f} | " + " | ".join(f"{k} {v:.2f}" for k, v in out.items()) + f"  -> {best}")
    ROWS.append(dict(dataset=ds, test_median_nn=float(np.median(target)), **{k.replace(" ", "_"): v for k, v in out.items()}, chosen=best))
pd.DataFrame(ROWS).to_csv("results_archive/fold_match.csv", index=False, float_format="%.4f")  # relative Wasserstein distances (Supporting Information Section S2.2)
print("results_archive/fold_match.csv written")

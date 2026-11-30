"""Compare a rerun of default configurations (L2) with the stored scores.
usage: python3 tools/compare_rerun.py NEW_RESULTS_DIR DATASET [STORED_DIR=results2]
Prints, per model and scheme, the stored and rerun RMSE/MAE (mean over the folds present in both per-fold caches)
and the relative difference. Deterministic models (IDW,
linear trend, kriging, RFs with fixed seeds) should agree to rounding; networks and generative models vary with
hardware, thread count and library versions (typically by a few per cent)."""
import glob, os, sys
import numpy as np, pandas as pd

new, ds = sys.argv[1], sys.argv[2]; old = sys.argv[3] if len(sys.argv) > 3 else "results2"
col = "MAE" if ds.startswith("sic2004") else "RMSE"


def agg(d):
    rows = []
    for f in glob.glob(os.path.join(d, ds, "cache", "*__*.csv")):
        m, rest = os.path.basename(f)[:-4].split("__"); sch, rep, k = rest.split("_")
        p = pd.read_csv(f, usecols=["obs", "pred"]); e = p.obs - p.pred
        rows.append((m, sch, rep, k, np.sqrt((e ** 2).mean()) if col == "RMSE" else e.abs().mean()))
    return pd.DataFrame(rows, columns=["model", "scheme", "rep", "fold", "score"]).set_index(["model", "scheme", "rep", "fold"]).score


a, b = agg(old), agg(new)
J = pd.concat({"stored": a, "rerun": b}, axis=1).dropna().groupby(level=["model", "scheme"]).mean()
J["rel_diff_%"] = 100 * (J.rerun / J.stored - 1)
print(f"{ds}: {col}, {len(J)} model/scheme pairs compared (folds present in both)")
print(J.round(4).to_string())

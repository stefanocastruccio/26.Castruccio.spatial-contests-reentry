"""Best-of entries: for every dataset, model and scheme, keep whichever of the default run (results2) and the tuned run
(results_tuned) has the lower competition metric (MAE for SIC2004, RMSE otherwise; mean over folds for CV schemes), and
copy its per-fold cache files to results_best/<dataset>/cache. Then run `RESULTS=results_best python collect.py` and
`python paper/make_tables.py results_best`. Writes results_best/choice.csv (which source each entry came from).
env: DEF (results2), TUN (results_tuned), OUT (results_best); DEF and TUN may point to a copy with the downloads of release v1.0 unpacked.
MODE=blind (the default; the paper's primary entries): use the tuned entry (configuration selected by inner
cross-validation on the training data) whenever it exists, without looking at the test set; the default only for models
that were not tuned. MODE=best: the better of the two on the test set, a sensitivity analysis only, written by default to
results_bestof."""
import glob, os, shutil
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
BLIND = os.environ.get("MODE", "blind") != "best"
DEF, TUN, OUT = (os.environ.get(k, os.path.join(H, v)) for k, v in
                 (("DEF", "results2"), ("TUN", "results_tuned"), ("OUT", "results_best" if BLIND else "results_bestof")))
# Without the release v1.0 predictions only the small leaderboards have caches: rebuilding the repository's own
# results_best / results_bestof from them would overwrite the committed selection records with partial ones. Allowed only
# into another directory (OUT=...), e.g. to check the small leaderboards.
if not glob.glob(os.path.join(DEF, "heaton", "cache", "*.csv")) and \
        os.path.realpath(OUT) in {os.path.realpath(os.path.join(H, d)) for d in ("results_best", "results_bestof")}:
    raise SystemExit(f"make_best.py: no per-location predictions under {DEF}/heaton/cache. Unpack the release v1.0 download "
                     "into the repository root first (README.md, L1); nothing written.")


def score(files, mae):
    per = []
    for f in files:
        d = pd.read_csv(f, usecols=["obs", "pred"])
        e = d.obs - d.pred
        per.append(e.abs().mean() if mae else np.sqrt((e ** 2).mean()))
    return float(np.mean(per))


# Only the paper's leaderboards (and SIC97 without elevation, kept for the blind choice) and the protocol's entrants;
# anything else a cache directory may hold is ignored.
import yaml
_P = yaml.safe_load(open(os.path.join(H, "protocol.yaml")))
KEYS = {b["dataset"] for b in _P["leaderboards"]} | {"sic97n"}
ENTRANTS = {e["class"] for e in _P["entrants"]}
import sys; sys.path.insert(0, H)
import models as Mod
APPLIES = lambda m, ds: m in ENTRANTS and Mod.applies(getattr(Mod, m), ds)  # protocol entrant, entered on this leaderboard
rows = []
for ddir in sorted(glob.glob(os.path.join(DEF, "*", "cache"))):
    ds = ddir.split(os.sep)[-2]
    if ds not in KEYS: continue
    if ds.endswith("f") and (ds.startswith("sic2004") or ds.startswith("kaust3a")): continue  # raw full-information runs (merged by tools/merge_fullinfo.py)
    mae = ds.startswith("sic2004")
    out = os.path.join(OUT, ds, "cache"); os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "*.csv")) + glob.glob(os.path.join(OUT, ds, "cv_predictions.csv")):
        os.remove(f)  # start from an empty cache: nothing left over from an earlier build or another source
    groups = {}
    for f in glob.glob(os.path.join(ddir, "*__*.csv")):
        m, rest = os.path.basename(f).split("__", 1)
        if not APPLIES(m, ds) or rest.split("_")[0] != "holdout": continue
        groups.setdefault((m, rest.split("_")[0]), []).append(f)
    for (m, sch), fd in groups.items():
        # tuned runs may cover fewer CV repeats: compare on the folds both have, and if the tuned run
        # wins, use its folds only
        pairs = [(f, os.path.join(TUN, ds, "cache", os.path.basename(f))) for f in fd]
        both = [(a, b) for a, b in pairs if os.path.exists(b)]
        use, sd, st = fd, score(fd, mae), np.nan
        if both and (sch != "spatial" or len(both) == len(fd)) and (sch != "holdout" or len(both) == len(fd)):
            sd, st = score([a for a, _ in both], mae), score([b for _, b in both], mae)
            if st < sd or BLIND: use = [b for _, b in both]
        for f in use: shutil.copy2(f, out)
        rows.append((ds, m, sch, sd, st, "tuned" if use is not fd else "default"))
    if BLIND:  # blind entry = the tuned run; it does not need a default run (e.g. a default that was never run)
        for f in glob.glob(os.path.join(TUN, ds, "cache", "*__*.csv")):
            m, rest = os.path.basename(f).split("__", 1)
            if not APPLIES(m, ds) or rest.split("_")[0] != "holdout" or (m, rest.split("_")[0]) in groups: continue
            shutil.copy2(f, out); rows.append((ds, m, rest.split("_")[0], np.nan, np.nan, "tuned (no default run)"))
# The six full-information leaderboards are merged beforehand by tools/merge_fullinfo.py (blind choice by inner CV).
pd.DataFrame(sorted(rows), columns=["dataset", "model", "scheme", "default", "tuned", "chosen"]).to_csv(os.path.join(OUT, "choice.csv"), index=False)
print(pd.DataFrame(rows, columns=["dataset", "model", "scheme", "default", "tuned", "chosen"]).groupby(["dataset", "chosen"]).size().unstack(fill_value=0))

# DeepKriging-P on the large datasets was trained on the CRC as five member jobs run in parallel, and the final job only
# loaded the members, so the recorded time is the loading time. Replace it with the summed member training time
# (minutes per member measured from the job logs, 4 cores each) so that times are comparable with the other entries.
DKP_MEMBER_MIN = {"heaton": 20.5, "heatonsim": 20.5, "kaust1a1": 14.0, "kaust1a2": 13.5, "kaust3a1z1": 10.5, "kaust3a1z2": 10.5,
                  "kaust3a2z1": 10.5, "kaust3a2z2": 10.5}
for ds, mins in DKP_MEMBER_MIN.items():
    for m in ("DeepKrigingPaperCoordsOnly", "TrendDeepKrigingPaper"):
        f = os.path.join(OUT, ds, "cache", f"{m}__holdout_0_0.csv")
        if not os.path.exists(f): continue
        c = pd.read_csv(f)
        if c.secs.max() < 60:  # loading time only: the default run trained on the CRC
            c["secs"] = 5 * mins * 60; c.to_csv(f, index=False); print("DeepKriging-P training time set:", ds, m)

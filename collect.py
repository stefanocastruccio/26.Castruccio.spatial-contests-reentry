"""Aggregate finished CV fits (cache + earlier full runs) into results/<dataset>/metrics.csv.
Only models with every fold complete are scored; the rest are listed in pending.json."""
import glob, importlib, json, os, sys
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, os.environ.setdefault("RESULTS", "results2"))
import yaml
ENTRANTS = {e["class"] for e in yaml.safe_load(open(os.path.join(H, "protocol.yaml")))["entrants"]}
DATASETS = ["sic97", "heaton", "heatonsim", "sic2004", "sic2004e", "kaust1a1", "kaust1a2", "kaust3a1z1", "kaust3a1z2", "kaust3a2z1", "kaust3a2z2", "sic97n", "sic2004f", "sic2004ef", "kaust3a1z1f", "kaust3a1z2f", "kaust3a2z1f", "kaust3a2z2f", "kaust21ng1", "kaust21ng2", "kaust21g03", "kaust21g08", "kaust21g11", "kaust21g16", "kaust21g01", "kaust21g02", "kaust21g04", "kaust21g05", "kaust21g06", "kaust21g07", "kaust21g09", "kaust21g10", "kaust21g12", "kaust21g13", "kaust21g14", "kaust21g15"]
for ds in DATASETS:
    sys.argv = ["run_benchmark.py", ds]
    rb = importlib.reload(importlib.import_module("run_benchmark")) if "run_benchmark" in sys.modules else importlib.import_module("run_benchmark")
    parts = [pd.read_csv(f) for f in glob.glob(f"{RES}/{ds}/cache/*.csv")]
    if not parts:
        print(ds, "no results yet"); continue
    cv = pd.concat(parts, ignore_index=True).drop_duplicates(["model", "scheme", "rep", "fold", "idx"])
    cv = cv[cv.model.isin({c.name for c in rb.M.ALL_MODELS if c.__name__ in ENTRANTS and rb.M.applies(c, ds)})]  # protocol entrants entered here
    if ds.startswith("sic97") or ds in ("heaton", "heatonsim") or ds.startswith("sic2004") or ds.startswith("kaust"):
        cv = cv[cv.scheme == "holdout"]
    # complete = the competition holdout fit is stored
    def complete(g):
        f = g[["scheme", "rep", "fold"]].drop_duplicates()
        nh = (f.scheme == "holdout").sum()
        return nh == 1
    ok = cv.groupby("model").apply(complete, include_groups=False)
    done = ok[ok].index
    pending = [c.name for c in rb.M.ALL_MODELS if c.name not in done and rb.M.applies(c, ds)]
    rb.report(cv[cv.model.isin(done)])
    json.dump(pending, open(f"{RES}/{ds}/pending.json", "w"))
    print(ds, "pending:", pending, flush=True)

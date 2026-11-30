"""Build the paper's entries on the six full-information leaderboards (SIC2004 routine and emergency, KAUST 3a).

The original participants had more than the coordinates: in SIC2004 ten earlier days at the stations, in KAUST 3a the other
variable of the pair. Our entrants receive the same information as an optional covariate (models.FULL; keys sic2004f,
sic2004ef, kaust3a1z1f, ...). For every tuned entrant the configuration is selected by inner cross-validation on the training
data over the union of its configurations without the covariate (the test-day-only runs) and with it; untuned entrants enter
with their full-information default run. This script writes the selected entries under the base keys, which every other
script reads, and moves the test-day-only runs to results_testday/ (read by paper/make_initial.py and claims.yaml).

usage: python3 tools/merge_fullinfo.py ROOT [base ...]     ROOT holds results2/ and results_tuned/ (repository with the downloads of release v1.0 unpacked)
Idempotent: if results_testday/<dir>/<base> exists, it is used as the test-day-only source.
"""
import glob, json, os, shutil, sys
import numpy as np, yaml

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
from models import FULL

ROOT = os.path.abspath(sys.argv[1])
BASES = sys.argv[2:] or list(FULL.values())
UNTUNED = {e["class"] for e in yaml.safe_load(open(os.path.join(H, "protocol.yaml")))["entrants"]
           if e.get("tuned") is False and e["class"] != "LinearTrend"}
INV = {b: f for f, b in FULL.items()}


def inner(tdir, m):
    f = os.path.join(tdir, "tuning", f"{m}__holdout_0_0.json")
    if not os.path.exists(f): return None
    s = [x for x in json.load(open(f))["scores"] if x is not None and np.isfinite(x)]
    return min(s) if s else None


def copy(src_dir, dst_dir, m, sub):
    for f in glob.glob(os.path.join(src_dir, sub, f"{m}__*")):
        os.makedirs(os.path.join(dst_dir, sub), exist_ok=True)
        (shutil.copytree if os.path.isdir(f) else shutil.copy2)(f, os.path.join(dst_dir, sub, os.path.basename(f)))


log = []
for base in BASES:
    full = INV[base]
    D = {k: os.path.join(ROOT, k, full) for k in ("results2", "results_tuned")}
    if not os.path.isdir(os.path.join(D["results_tuned"], "tuning")):
        print(f"{base}: no full-information results under {ROOT}; skipped"); continue
    old = {}
    for k in ("results2", "results_tuned"):  # test-day-only runs -> results_testday (once)
        cur, arc = os.path.join(ROOT, k, base), os.path.join(ROOT, "results_testday", k, base)
        if not os.path.isdir(arc) and os.path.isdir(cur):
            os.makedirs(os.path.dirname(arc), exist_ok=True); shutil.move(cur, arc)
        shutil.rmtree(cur, ignore_errors=True); os.makedirs(os.path.join(cur, "cache"), exist_ok=True)
        old[k] = arc
    # defaults: the full-information default runs (and any non-cache records, e.g. deepspat fallback notes)
    for f in glob.glob(os.path.join(D["results2"], "*")):
        if os.path.basename(f) == "cache":
            for c in glob.glob(os.path.join(f, "*.csv")): shutil.copy2(c, os.path.join(ROOT, "results2", base, "cache"))
        elif os.path.isfile(f) and not f.endswith((".csv", ".json")): shutil.copy2(f, os.path.join(ROOT, "results2", base))
    # tuned: blind choice per model
    models = {os.path.basename(f).split("__")[0] for t in (D["results_tuned"], old["results_tuned"])
              for f in glob.glob(os.path.join(t, "tuning", "*__holdout_0_0.json"))}
    dst = os.path.join(ROOT, "results_tuned", base)
    for m in sorted(models - UNTUNED):
        cb, cf = inner(old["results_tuned"], m), inner(D["results_tuned"], m)
        use_full = cf is not None and (cb is None or cf < cb)
        src = D["results_tuned"] if use_full else old["results_tuned"]
        copy(src, dst, m, "tuning"); copy(src, dst, m, "cache")
        log.append((base, m, cb, cf, "with" if use_full else "without"))
    json.dump({"source": f"{full} (full information) merged with the test-day-only runs by inner-CV score",
               "choices": [dict(model=m, inner_without=cb, inner_with=cf, uses_extra_information=u == "with") for b, m, cb, cf, u in log if b == base]},
              open(os.path.join(dst, "fullinfo_choice.json"), "w"), indent=1)
    print(f"{base}: {sum(1 for l in log if l[0] == base and l[4] == 'with')} of {sum(1 for l in log if l[0] == base)} tuned entrants use the extra information")

"""Reconstruction of the inline step that assembled the per-fold records
(results_tuned_lr<rate>/<key>/tuning/folds/DeepSpat__holdout_0_0/fold<k>.json, written by deepspat_lr_fold.py / deepspat_lr_fold.sh) into the
tuning record tune.py would write for the default configuration: DeepSpat__holdout_0_0.json, partial/.../0.json and, if a fold
did not complete, deepspat_failed.txt. The original 2026-11-20 commands were run inline and not saved; this script reproduces
the stored files of an earlier commit of the working repository byte for byte (checked 2026-11-25).
usage: python3 deepspat_lr_assemble.py <results_tuned_lr<rate>/<key>>"""
import json, math, os, sys
d = sys.argv[1]; t = os.path.join(d, "tuning"); fd = os.path.join(t, "folds", "DeepSpat__holdout_0_0")
recs = [json.load(open(os.path.join(fd, f"fold{k}.json"))) for k in range(5)]
ok = [r for r in recs if r.get("score") is not None]
scores = [r.get("score") for r in recs]; errs = [r.get("error", "") or "" for r in recs]
bad = [k for k, s in enumerate(scores) if s is None]
score = float(sum(ok_s["score"] for ok_s in ok) / 5) if not bad else math.inf
err = "" if not bad else "; ".join(f"fold {k}: {errs[k]}" for k in bad)
note = ("inner CV of the default configuration only, one SGE GPU job per fold (cluster/record/cap/); "
        "no refit, no test predictions, no cache.")
if bad:
    note += (f" Mean of the {len(ok)} completed folds: {sum(r['score'] for r in ok) / len(ok):.5f} "
             "(informational; the record is Infinity as tune.py would write it).")
secs = round(sum(r["secs"] if r.get("secs") is not None else 72000.0 for r in recs), 1)  # a capped fold = 20 h
rec = dict(best=0, chosen={}, scores=[score], errors=[err], configs=[{}], metric=ok[0]["metric"],
           inner="spatial" if ok[0]["inner"].startswith("spatial") else "random", tune_n=ok[0]["n_fit"] + ok[0]["n_val"],
           inner_folds=len(recs), secs=secs, lr_scale=ok[0]["lr_scale"], fold_scores=scores, fold_errors=errs, note=note)
json.dump(rec, open(os.path.join(t, "DeepSpat__holdout_0_0.json"), "w"), indent=1)
p = os.path.join(t, "partial", "DeepSpat__holdout_0_0"); os.makedirs(p, exist_ok=True)
json.dump([score, err], open(os.path.join(p, "0.json"), "w"))
if bad:
    k = bad[0]; job = recs[k].get("job"); host = recs[k].get("host")
    open(os.path.join(d, "deepspat_failed.txt"), "w").write(f"fold {k}: {errs[k]} (job {job}, {host})\n")

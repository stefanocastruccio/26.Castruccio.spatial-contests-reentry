"""deepspat inner CV at one learning-rate scale, ONE inner fold per call, recording
the fold's inner RMSE or its failure. Same folds and settings as tune.py on the default configuration (LARGE=1e9: no
subsample; heaton: cloud-mask folds; random folds otherwise). No refit, no test-set prediction.
usage: DS_LR_SCALE=<rate> python deepspat_lr_fold.py <worktree> <results_dir> <dataset> <fold>"""
import sys, os, json, time, subprocess, traceback
W, RES, ds, k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.path.insert(0, W); os.chdir(W)
_run = subprocess.run
def run_tee(*a, **kw):  # keep R's stderr in the job log AND in the failure record
    kw.setdefault("stderr", subprocess.PIPE); kw.setdefault("text", True)
    r = _run(*a, **{**kw, "check": False}); sys.stderr.write(r.stderr or "")
    if kw.get("check", True) and r.returncode:
        raise subprocess.CalledProcessError(r.returncode, a[0], stderr=r.stderr)
    return r
subprocess.run = run_tee
import numpy as np, models as M, tune as T
M.set_dataset(ds); data, _ = M.load(ds)
train = data.iloc[np.where(data.split == "train")[0]].reset_index(drop=True)
assert len(train) <= T.LARGE, "LARGE must be 1e9 (no subsample)"
spatial = ds in T.SPATIAL_GAP; metric = "MAE" if ds.startswith("sic2004") else "RMSE"
folds = T.inner_folds(train, spatial)
tr, va = folds[k]
out = os.path.join(RES, ds, "tuning", "folds", "DeepSpat__holdout_0_0"); os.makedirs(out, exist_ok=True)
rec = dict(dataset=ds, fold=k, n_folds=len(folds), lr_scale=os.environ.get("DS_LR_SCALE"), metric=metric,
           inner="spatial (cloud-mask folds)" if spatial and ds in ("heaton", "heatonsim") else ("spatial" if spatial else "random"),
           n_fit=int(len(tr)), n_val=int(len(va)), host=os.uname().nodename, job=os.environ.get("JOB_ID"))
t0 = time.time()
try:
    m = M.DeepSpat().fit(train.iloc[tr].reset_index(drop=True))
    p = m.predict(train.iloc[va].reset_index(drop=True))[0]
    rec.update(score=float(T.score(train.lz.to_numpy()[va], p, metric)), error="")
except Exception as e:
    err = getattr(e, "stderr", "") or ""
    tail = [l for l in err.splitlines() if l.strip()][-15:]
    rec.update(score=None, error=repr(e)[:300], r_stderr_tail=tail, traceback=traceback.format_exc()[-1500:])
rec["secs"] = round(time.time() - t0, 1)
json.dump(rec, open(os.path.join(out, f"fold{k}.json"), "w"), indent=1)
print(json.dumps({x: rec[x] for x in ("dataset", "fold", "lr_scale", "score", "error", "secs")}))

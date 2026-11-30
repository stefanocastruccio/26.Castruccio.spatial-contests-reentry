"""Fit the predictors on one leaderboard with their default configuration and score them on the competition test set.

usage: python run_benchmark.py <dataset> [ModelClass ...]   (dataset keys: protocol.yaml)

Every leaderboard uses the competition's own split (column "split" of the data: training and test locations); the
predictors are fitted on the training locations and predict the test locations ("holdout" in the outputs).

Outputs ($RESULTS/<dataset>/, default results2/; per-fold cache with 19 predictive quantiles): cv_predictions.csv,
metrics.csv, metrics_by_rep.csv
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M

DATASET = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, os.environ.get("RESULTS", "results2"), DATASET); os.makedirs(OUT, exist_ok=True)
M.set_dataset(DATASET)
data, grid = M.load(DATASET)


def folds():
    """The competition split: fitted on the training locations, scored on the test locations."""
    yield "holdout", 0, 0, np.where(data.split == "train")[0], np.where(data.split == "test")[0]


CACHE = os.path.join(OUT, "cache"); os.makedirs(CACHE, exist_ok=True)


def run_one(cls, scheme, rep, k, tr, te):
    """One fit; cached per (model, fold) so an interrupted run resumes."""
    f = os.path.join(CACHE, f"{cls.__name__}__{scheme}_{rep}_{k}.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    M.set_dataset(DATASET)  # worker processes start with the default
    os.environ["DK_CKPT"] = f[:-4]  # per-member checkpoints for long DeepKriging fits (ignored by other models)
    import warnings; warnings.filterwarnings("ignore")
    t = time.time()
    try:
        m = cls().fit(data.iloc[tr].reset_index(drop=True))
    except M.MemberDone:  # cluster mode: one DeepKriging member trained and checkpointed; no prediction
        print(f"{cls.__name__} member {os.environ['DK_ONLY']} saved", flush=True); os._exit(0)
    res = m.predict(data.iloc[te].reset_index(drop=True))
    mu, var, Q = (*res, None)[:3]
    if Q is None and var is not None:  # Gaussian native uncertainty -> quantiles
        Q = mu[:, None] + np.sqrt(var)[:, None] * norm.ppf(M.QLEVELS)[None, :]
    out = pd.DataFrame(dict(model=cls.name, family=cls.family, scheme=scheme, rep=rep,
                             fold=k, idx=te, obs=data["lz"].to_numpy()[te], pred=mu,
                             var=np.nan if var is None else var, secs=time.time() - t))
    for j, lev in enumerate(M.QLEVELS):
        out[f"q{int(round(lev * 100)):02d}"] = np.nan if Q is None else Q[:, j]
    out.to_csv(f, index=False, float_format="%.5g")
    import glob as _g
    for c in _g.glob(f[:-4] + ".m*.pt"): os.remove(c)
    return out


def crps_gauss(y, mu, s):
    z = (y - mu) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_quantiles(y, Q, levels=None):
    """CRPS approximated by twice the mean pinball loss over the stored quantile levels."""
    levels = M.QLEVELS if levels is None else levels
    d = y[:, None] - Q
    return np.mean(2 * np.mean(np.maximum(levels * d, (levels - 1) * d), axis=1))


def metrics(g):
    e = g.pred - g.obs
    out = dict(RMSE=np.sqrt((e**2).mean()), MAE=e.abs().mean(), Bias=e.mean(),
               R2=1 - (e**2).sum() / ((g.obs - g.obs.mean())**2).sum(),
               r=np.corrcoef(g.pred, g.obs)[0, 1] if g.pred.std() > 0 else np.nan,  # Pearson r (SIC97 metric)
               RMSE_ppm=np.sqrt(((np.exp(g.pred) - np.exp(g.obs))**2).mean()))  # not used (kept so stored metrics files are reproduced exactly)
    if "q05" in g and g["q05"].notna().all():  # native predictive quantiles
        out["Cov90"] = ((g.obs >= g.q05) & (g.obs <= g.q95)).mean()
        out["CRPS"] = crps_quantiles(g.obs.to_numpy(), g[[f"q{int(round(l * 100)):02d}" for l in M.QLEVELS]].to_numpy())
    return pd.Series(out)


def report(cv):
    keys = ["model", "family", "scheme", "rep"]
    by_rep = pd.DataFrame([{**dict(zip(keys, k)), **metrics(g)} for k, g in cv.groupby(keys)])
    by_rep.to_csv(os.path.join(OUT, "metrics_by_rep.csv"), index=False)
    agg = by_rep.groupby(["model", "family", "scheme"]).agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.drop(columns=[c for c in agg.columns if c.startswith("rep_")]).reset_index()
    secs = cv.groupby(["model", "scheme"]).secs.mean().rename("fit_secs").reset_index()
    agg = agg.merge(secs, on=["model", "scheme"])
    agg.to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(f"\n== {DATASET}: competition test set ==")
        print(agg.sort_values("RMSE_mean")[
            ["model", "RMSE_mean", "MAE_mean", "R2_mean", "Cov90_mean", "CRPS_mean", "fit_secs"]].round(3).to_string(index=False))


if __name__ == "__main__":
    only = sys.argv[2:]
    todo = [c for c in M.ALL_MODELS if (not only or c.__name__ in only) and M.applies(c, DATASET)]
    jobs = [(c, *f) for c in todo for f in folds()]
    print(f"{DATASET}: {len(todo)} models, {len(jobs)} fits", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=int(os.environ.get("NJOBS", 4)), verbose=10)(delayed(run_one)(*j) for j in jobs)  # tabular FMs: NJOBS=1 + TORCH_THREADS=4
    cv = pd.concat(res, ignore_index=True)
    path = os.path.join(OUT, "cv_predictions.csv")
    if os.path.exists(path):  # merge with earlier runs of other models
        old = pd.read_csv(path)
        cv = pd.concat([old[~old.model.isin(cv.model.unique())], cv], ignore_index=True)
    cv.to_csv(path, index=False)
    print(f"CV done in {time.time()-t0:.0f}s", flush=True)
    report(cv)


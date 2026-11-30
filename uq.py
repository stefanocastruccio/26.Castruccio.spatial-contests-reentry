"""Uncertainty quantification from saved CV predictions (no refitting).

Two tracks per model, CV scheme and repeat:
  native     : the model's own 19 predictive quantiles (5%..95%), stored per point:
               Gaussian for kriging/GP/linear/RF+RK, quantile forests for RF/RFsp,
               ensemble spread + validation noise for NN/GCN/GeoCLIP, samples for diffusion.
  conformal  : cross-conformal predictive distribution for every model: the
               prediction plus the empirical pool of out-of-sample residuals from
               the *other* folds of the same CV run. Under spatial CV the pool comes
               from other held-out blocks, so it reflects extrapolation error.
Scores (log scale): CRPS (primary ranking; both tracks approximated identically by
twice the mean pinball loss over the 19 levels), 90% interval coverage,
mean interval width, interval score (Gneiting & Raftery 2007, alpha = 0.1).
Output: $RESULTS/<dataset>/uq_metrics.csv (default results2)
"""
import glob, os
import numpy as np, pandas as pd
from scipy.stats import norm

H = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(H, os.environ.get("RESULTS", "results2"))
import sys, yaml; sys.path.insert(0, H)
ENTRANTS = {e["class"] for e in yaml.safe_load(open(os.path.join(H, "protocol.yaml")))["entrants"]}
ALPHA = 0.1
LEVELS = np.round(np.arange(0.05, 0.951, 0.05), 2)
QCOLS = [f"q{int(round(l * 100)):02d}" for l in LEVELS]


def load_cv(ds):
    import models as Mod  # protocol entrants entered on this leaderboard only; anything else in the cache is ignored
    ok = {c.name for c in Mod.ALL_MODELS if c.__name__ in ENTRANTS and Mod.applies(c, ds)}
    parts = [pd.read_csv(f) for f in glob.glob(f"{RES}/{ds}/cache/*.csv")]
    parts = [p[p.model.isin(ok)] for p in parts]
    cv = pd.concat(parts, ignore_index=True).drop_duplicates(["model", "scheme", "rep", "fold", "idx"])
    return cv[cv.scheme == "holdout"] if ds.startswith("sic97") or ds in ("heaton", "heatonsim") or ds.startswith("sic2004") or ds.startswith("kaust") else cv


def interval_score(lo, hi, y):
    return (hi - lo) + 2 / ALPHA * np.maximum(lo - y, 0) + 2 / ALPHA * np.maximum(y - hi, 0)


def crps_quantiles(y, Q):
    d = y[:, None] - Q
    return 2 * np.mean(np.maximum(LEVELS * d, (LEVELS - 1) * d), axis=1)


def crps_empirical(y, mu, pool):
    """CRPS of the ensemble {mu + r : r in pool} at each y, via sorted cumulative sums.
    CRPS = E|X - y| - 0.5 E|X - X'|."""
    r = np.sort(pool); m = len(r); c = np.r_[0, np.cumsum(r)]
    t = y - mu                                       # compare residual pool to t
    k = np.searchsorted(r, t)                        # number of pool values below t
    e_abs = (k * t - c[k]) + (c[m] - c[k] - (m - k) * t)
    e_pair = 2 * np.sum(r * (2 * np.arange(1, m + 1) - m - 1)) / m**2
    return e_abs / m - 0.5 * e_pair


def score_group(g):
    out = {}
    y, mu = g.obs.to_numpy(), g.pred.to_numpy()
    if g["q05"].notna().all():  # native predictive quantiles
        Q = g[QCOLS].to_numpy(); lo, hi = g.q05.to_numpy(), g.q95.to_numpy()
        out["native"] = dict(CRPS=np.mean(crps_quantiles(y, Q)), Cov90=np.mean((y >= lo) & (y <= hi)),
                             Width90=np.mean(hi - lo), IS90=np.mean(interval_score(lo, hi, y)))
    if g.fold.nunique() < 2:  # single holdout fold: no out-of-fold residual pool
        return out
    crps, cov, wid, isc = [], [], [], []
    for k, gk in g.groupby("fold"):
        pool = (g.obs - g.pred)[g.fold != k].to_numpy()
        yk, mk = gk.obs.to_numpy(), gk.pred.to_numpy()
        qp = np.quantile(pool, LEVELS)  # same 19 levels as the native track
        lo, hi = mk + qp[0], mk + qp[-1]
        crps.append(crps_quantiles(yk, mk[:, None] + qp[None, :])); cov.append((yk >= lo) & (yk <= hi))
        wid.append(np.full(len(yk), qp[-1] - qp[0])); isc.append(interval_score(lo, hi, yk))
    out["conformal"] = dict(CRPS=np.mean(np.concatenate(crps)), Cov90=np.mean(np.concatenate(cov)),
                            Width90=np.mean(np.concatenate(wid)), IS90=np.mean(np.concatenate(isc)))
    return out


if __name__ == "__main__":
    for ds in ["sic97", "heaton", "heatonsim", "sic2004", "sic2004e", "kaust1a1", "kaust1a2", "kaust3a1z1", "kaust3a1z2", "kaust3a2z1", "kaust3a2z2", "sic97n", "sic2004f", "sic2004ef", "kaust3a1z1f", "kaust3a1z2f", "kaust3a2z1f", "kaust3a2z2f", "kaust21ng1", "kaust21ng2", "kaust21g03", "kaust21g08", "kaust21g11", "kaust21g16", "kaust21g01", "kaust21g02", "kaust21g04", "kaust21g05", "kaust21g06", "kaust21g07", "kaust21g09", "kaust21g10", "kaust21g12", "kaust21g13", "kaust21g14", "kaust21g15"]:
        if not os.path.exists(f"{RES}/{ds}/metrics.csv"):
            continue
        cv = load_cv(ds)
        rows = []
        for (model, family, scheme, rep), g in cv.groupby(["model", "family", "scheme", "rep"]):
            for track, sc in score_group(g).items():
                rows.append(dict(model=model, family=family, scheme=scheme, rep=rep, track=track, **sc))
        R = pd.DataFrame(rows).groupby(["model", "family", "scheme", "track"])[["CRPS", "Cov90", "Width90", "IS90"]].mean().reset_index()
        R.to_csv(f"{RES}/{ds}/uq_metrics.csv", index=False)
        print(f"\n===== {ds}")
        for s in ("random", "spatial"):
            d = R[R.scheme == s].sort_values("CRPS")
            print(f"-- {s} CV (sorted by CRPS)")
            print(d[["model", "track", "CRPS", "Cov90", "Width90", "IS90"]].round(3).to_string(index=False))

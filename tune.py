"""Hyperparameter tuning with an equal budget for every model, on training data only.

For each (leaderboard, model), N_CONFIGS configurations (the default plus N_CONFIGS-1 random draws from SPACE) are
scored by INNER-fold cross-validation on the competition's training data (folds shaped like the cloud gaps on MODIS and its
simulated version, random folds elsewhere), with the competition metric (MAE for SIC2004, RMSE otherwise). The best
configuration is refitted on all training data and predicts the test locations. Output: per-fold cache files in
$RESULTS (default results_tuned)/<dataset>/cache, in the same format as run_benchmark.py, plus the chosen configuration
and the CV scores of all configurations in .../tuning/. Resumable.

usage: python tune.py <dataset> <ModelClass> [ModelClass ...]
env: RESULTS (results_tuned), N_CONFIGS (20), INNER (5), NJOBS (4)
"""
import json, os, sys, time, warnings, zlib
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import models as M

N_CONFIGS = int(os.environ.get("N_CONFIGS", 20)); INNER = int(os.environ.get("INNER", 5))
# Every configuration is scored by INNER-fold cross-validation on all training points, as in the paper.
MLP = {"hidden": [(32, 32), (64, 64), (64, 64, 32), (128, 64), (128, 128, 64), (256, 128, 64), (128,) * 4,
                  (256,) * 4, (512, 256, 128), (64,) * 5, (128,) * 6, (256, 256, 128, 64, 32)], "dropout": [0.0, 0.05, 0.1, 0.2, 0.3],
       "wd": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1], "lr": [3e-4, 1e-3, 3e-3, 1e-2], "lr_large": [3e-4, 1e-3, 3e-3]}
DK = {"width": [50, 100, 200, 400], "depth": [2, 3, 4, 5], "dropout": [0.0, 0.1, 0.2, 0.5], "lr": [3e-4, 1e-3, 3e-3],
      "batch": [32, 64, 256], "epochs": [100, 200, 400], "min_levels": [1, 2, 3], "max_levels": [3, 4, 5]}
DKB = {"res_override": [None, (3, 6, 9), (5, 10, 15), (8, 16, 32), (4, 8, 16, 32)], "theta_mult": [1.5, 2.5, 4.0]}
VGM = {"vmodel": ["sph", "exp", "gau", "mat"], "n_lags": [10, 15, 20, 30], "cutoff_frac": [0.25, 1 / 3, 0.5, 0.7],
       "nmax": [16, 32, 64, 128]}
RF = {"min_leaf": [1, 2, 5, 10, 20], "max_feat": [0.2, 0.33, 0.5, 0.75, 1.0], "tree_mult": [0.5, 1.0, 2.0]}
GEN = {"hidden": [64, 128, 256], "gen_depth": [2, 3, 4, 5], "drop": [0.0, 0.1, 0.2], "wd": [1e-4, 1e-3, 1e-2], "gen_lr": [3e-4, 1e-3, 3e-3],
       "steps_small": [250, 500, 1000, 2000], "steps_large": [10000, 20000, 40000]}
GCN = {"hidden": [16, 32, 64], "layers": [2, 3, 4, 6], "hops": [2, 3, 5, 8], "dropout": [0.0, 0.1, 0.2],
       "wd": [1e-4, 1e-3, 1e-2], "lr": [1e-3, 3e-3, 1e-2]}
SPACE = {"IDW": {"power": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0], "k_large": [8, 16, 32, 64]},
         "LinearTrend": {},
         "OrdinaryKriging": VGM, "RegressionKriging": VGM, "UniversalKriging": VGM,
         "GaussianProcess": {"nu": [0.5, 1.5, 2.5], "n_sub": [500, 1000, 2000], "k_nn": [32, 64, 128, 256]},
         "RandomForest": RF, "RFsp": dict(RF, n_ref=[50, 100, 200]), "RFResidualKriging": dict(RF, vmodel=VGM["vmodel"]),
         "CoordMLP": MLP, "CoordCovMLP": MLP, "TrendCoordMLP": MLP,
         "DeepKrigingCoordsOnly": dict(MLP, **DKB), "DeepKriging": dict(MLP, **DKB), "TrendDeepKriging": dict(MLP, **DKB),
         "DeepKrigingPaperCoordsOnly": DK, "DeepKrigingPaper": DK, "TrendDeepKrigingPaper": DK,
         "Diffusion": dict(DKB, **GEN), "FlowMatching": dict(DKB, **GEN, ode_steps=[10, 20, 50]),
         "GCN": GCN, "GCNLabel": GCN,
         "GeoCLIPOnly": dict(MLP, n_pca=[8, 16, 32, 64]),
         "SatCLIPMLP": dict(MLP, n_pca=[8, 16, 32, 64]),
         "TabPFN": {"n_estimators": [4, 8, 16, 32], "context": [2000, 5000, 10000]},
         "TabICL": {"n_estimators": [4, 8, 16, 32], "context": [5000, 10000, 20000]},
         "GradientBoosting": {"n_estimators": [200, 500, 1000], "learning_rate": [0.02, 0.05, 0.1], "num_leaves": [15, 31, 63, 127],
                              "min_child": [5, 10, 20, 50], "feat_frac": [0.6, 0.8, 1.0], "rot": [1, 4, 8]},
         "NNGLS": {"hidden": [(16,), (32, 16), (64, 32), (64, 64, 32)], "lr": [1e-3, 3e-3, 1e-2], "wd": [1e-4, 1e-3, 1e-2, 1e-1],
                   "m_nn": [10, 15, 30], "rounds": [1, 2, 3]},
         "VecchiaGP": {"nu": [0.5, 1.5, 2.5], "m": [10, 20, 30, 50], "m_pred": [30, 60, 120], "trend": [True, False]},
         "TabPFN35": {"n_estimators": [4, 8, 16, 32], "context": [10000, 25000, 50000]},
         "DeepSpat": {"arch": ["full", "nolft", "rbf2"], "r": [25, 50, 100], "m": [15, 25], "nsteps": [150, 300]},  # run on the CRC (results_dspilot), at the learning-rate scale (DS_LR_SCALE) chosen per key by inner CV
         "NeuralProcess": {"k": [16, 32, 64], "d_model": [32, 64, 128], "n_layers": [1, 2, 3], "lr": [3e-4, 1e-3, 3e-3],
                           "steps": [2000, 4000, 8000]}}
COMPETITION = ("sic97", "sic97n", "heaton", "heatonsim", "sic2004", "sic2004e", "sic2004f", "sic2004ef")
SPATIAL_GAP = ("heaton", "heatonsim")  # outer test set = contiguous gaps -> spatial inner folds


def configs(cname, seed):
    """Default (empty dict) + random draws, distinct, reproducible."""
    space, rng, out = SPACE[cname], np.random.default_rng(seed), [{}]
    keys = list(space)
    for _ in range(2000):
        if len(out) >= N_CONFIGS or not keys: break
        c = {k: space[k][rng.integers(len(space[k]))] for k in keys}
        c = {k: (tuple(v) if isinstance(v, list) else v) for k, v in c.items()}
        if c not in out: out.append(c)
    return out


def make(cls, cfg):
    return type(cls.__name__, (cls,), dict(cfg)) if cfg else cls


def score(y, p, metric):
    return np.mean(np.abs(p - y)) if metric == "MAE" else np.sqrt(np.mean((p - y) ** 2))


_CLOUD = {}


def cloud_folds(train, seed=0):
    """MODIS inner folds that imitate the test gaps: in each fold, the training pixels covered by the real cloud mask
    (all pixels missing from the released image), shifted and flipped at random, are held out."""
    if "grid" not in _CLOUD:
        h = pd.read_csv(os.path.join(HERE, "data", "heaton", "all_sat_temps.csv"), usecols=["Lon", "Lat", "MaskTemp"])
        lat, lon = np.sort(h.Lat.unique()), np.sort(h.Lon.unique())
        G = np.zeros((len(lat), len(lon)), bool)
        G[np.searchsorted(lat, h.Lat), np.searchsorted(lon, h.Lon)] = h.MaskTemp.isna().to_numpy()
        _CLOUD.update(grid=G, lat=lat, lon=lon)
    G, lat, lon = _CLOUD["grid"], _CLOUD["lat"], _CLOUD["lon"]
    i, j = np.searchsorted(lat, train.lat.to_numpy()), np.searchsorted(lon, train.lon.to_numpy())
    rng, f = np.random.default_rng(seed), []
    while len(f) < INNER:
        H = np.roll(G, (int(rng.integers(G.shape[0])), int(rng.integers(G.shape[1]))), axis=(0, 1))
        if rng.random() < 0.5: H = H[::-1]
        if rng.random() < 0.5: H = H[:, ::-1]
        hide = H[i, j]
        if 0.1 < hide.mean() < 0.5:
            f.append((np.where(~hide)[0], np.where(hide)[0]))
    return f


def inner_folds(train, spatial, seed=0, n_use=None):
    if spatial and "lat" in train and os.environ.get("CLOUD_FOLDS", "1") == "1" and M.DATASET in ("heaton", "heatonsim"):
        return cloud_folds(train, seed)[:n_use]
    if spatial:
        lab = KMeans(INNER, n_init=10, random_state=seed).fit_predict(M.xy(train))
        f = [(np.where(lab != k)[0], np.where(lab == k)[0]) for k in range(INNER)]
    else:
        f = list(KFold(INNER, shuffle=True, random_state=seed).split(train))
    return f[:n_use]


def cv_score(ds, cls, cfg, train, spatial, metric, n_use=None, part=None):
    if part and os.path.exists(part):  # per-configuration checkpoint: survives restarts mid-fold
        r = json.load(open(part)); return r[0], r[1]
    r = _cv_score(ds, cls, cfg, train, spatial, metric, n_use)
    if part: json.dump(list(r), open(part, "w"))
    return r


def _cv_score(ds, cls, cfg, train, spatial, metric, n_use=None):
    M.set_dataset(ds); import warnings; warnings.filterwarnings("ignore")
    errs = []
    for tr, va in inner_folds(train, spatial, n_use=n_use):
        try:
            m = make(cls, cfg)().fit(train.iloc[tr].reset_index(drop=True))
            p = m.predict(train.iloc[va].reset_index(drop=True))[0]
            errs.append(score(train.lz.to_numpy()[va], p, metric))
        except Exception as e:  # a configuration that fails is simply not selected
            return np.inf, repr(e)[:200]
    return float(np.mean(errs)), ""


def outer_folds(ds, data):
    if ds in COMPETITION or ds.startswith("kaust"):
        yield "holdout", 0, 0, np.where(data.split == "train")[0], np.where(data.split == "test")[0], ds in SPATIAL_GAP
        return
    for rep in range(int(os.environ.get("REPEATS", 1))):
        for k, (tr, te) in enumerate(KFold(10, shuffle=True, random_state=rep).split(data)):
            yield "random", rep, k, tr, te, False
    lab = KMeans(10, n_init=20, random_state=0).fit_predict(M.xy(data))
    for k in range(10):
        yield "spatial", 0, k, np.where(lab != k)[0], np.where(lab == k)[0], True


def main():
    ds, names = sys.argv[1], sys.argv[2:]
    M.set_dataset(ds); data, _ = M.load(ds)
    OUT = os.path.join(HERE, os.environ.get("RESULTS", "results_tuned"), ds)
    os.makedirs(os.path.join(OUT, "cache"), exist_ok=True); os.makedirs(os.path.join(OUT, "tuning"), exist_ok=True)
    metric = "MAE" if ds.startswith("sic2004") else "RMSE"
    nj = int(os.environ.get("NJOBS", 4))
    for cname in names:
        cls = getattr(M, cname)
        if not M.applies(cls, ds): continue
        for scheme, rep, k, tr, te, spatial in outer_folds(ds, data):
            f = os.path.join(OUT, "cache", f"{cname}__{scheme}_{rep}_{k}.csv")
            if os.path.exists(f): continue
            t0 = time.time()
            train = data.iloc[tr].reset_index(drop=True)
            cfgs = configs(cname, seed=zlib.crc32(f"{M.base(ds)}|{cname}|{scheme}|{rep}|{k}".encode()))  # full-information versions: same configurations as their base
            tt = train
            pdir = os.path.join(OUT, "tuning", "partial", f"{cname}__{scheme}_{rep}_{k}"); os.makedirs(pdir, exist_ok=True)
            if os.environ.get("CFG_ONLY") is not None:  # cluster mode: score one configuration and stop
                i = int(os.environ["CFG_ONLY"])
                if i < len(cfgs):
                    r = cv_score(ds, cls, cfgs[i], tt, spatial, metric, None, os.path.join(pdir, f"{i}.json"))
                    print(f"{ds} {cname} {scheme}{rep}/{k} cfg {i}: {metric}={r[0]:.4g} {time.time() - t0:.0f}s", flush=True)
                continue
            res = Parallel(n_jobs=nj)(delayed(cv_score)(ds, cls, c, tt, spatial, metric, None,
                                                        os.path.join(pdir, f"{i}.json")) for i, c in enumerate(cfgs))
            sc = np.array([r[0] for r in res], float); sc[~np.isfinite(sc)] = np.inf  # failed or NaN scores are never chosen
            best = int(np.argmin(sc))
            M.set_dataset(ds)
            t_fit = time.time()  # the cache records the refit alone; the tuning record keeps the whole job
            m = make(cls, cfgs[best])().fit(train)
            out = m.predict(data.iloc[te].reset_index(drop=True))
            mu, var, Q = (*out, None)[:3]
            if Q is None and var is not None:
                Q = mu[:, None] + np.sqrt(var)[:, None] * norm.ppf(M.QLEVELS)[None, :]
            df = pd.DataFrame(dict(model=cls.name, family=cls.family, scheme=scheme, rep=rep, fold=k, idx=te,
                                   obs=data["lz"].to_numpy()[te], pred=mu, var=np.nan if var is None else var,
                                   secs=time.time() - t_fit))
            for j, lev in enumerate(M.QLEVELS):
                df[f"q{int(round(lev * 100)):02d}"] = np.nan if Q is None else Q[:, j]
            df.to_csv(f, index=False, float_format="%.5g")
            json.dump(dict(best=best, chosen={k_: (list(v) if isinstance(v, tuple) else v) for k_, v in cfgs[best].items()},
                           scores=[r[0] for r in res], errors=[r[1] for r in res],
                           configs=[{k_: (list(v) if isinstance(v, tuple) else v) for k_, v in c.items()} for c in cfgs],
                           metric=metric, inner=("spatial" if spatial else "random"), tune_n=len(tt), inner_folds=INNER, secs=time.time() - t0),
                      open(os.path.join(OUT, "tuning", f"{cname}__{scheme}_{rep}_{k}.json"), "w"), indent=1)
            print(f"{ds} {cname} {scheme}{rep}/{k}: best #{best} {metric}={res[best][0]:.4g} (default {res[0][0]:.4g}) "
                  f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

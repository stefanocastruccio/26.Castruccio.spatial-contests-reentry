"""Spatial prediction models for the competition leaderboards (SIC97, SIC2004, MODIS and its simulated version, KAUST).

Every model exposes   fit(train_df) -> self   and   predict(df) -> (mean, var|None)
on the log-target scale (column "lz"). Features are rebuilt inside each fold from
the training data only (scalers, dummy columns, variograms, basis knots), so CV
is leak-free. Call set_dataset(name) before fitting (the dataset keys of protocol.yaml).

Large-n adaptations (n > LARGE: MODIS and KAUST): local kriging with the
NMAX nearest neighbours, variogram on a subsample, nearest-neighbour GP,
reference-point RFsp, k-NN IDW, fewer trees, mini-batch NN training.
"""
import os, time
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C

KAUST = ("kaust1a1", "kaust1a2", "kaust3a1z1", "kaust3a1z2", "kaust3a2z1", "kaust3a2z2")
# First KAUST competition (Huang et al. 2021): Sub-competition 2a (non-Gaussian Tukey g-and-h fields NG1, NG2) and the
# sixteen Gaussian fields of Sub-competition 1b (G3, G8, G11, G16 entered first, by design before any run; the other twelve
# added later). 90,000 training and 10,000 test locations on the unit square; data/kaust2021/.
# K1B: the 1b fields reported (single source for every script).
K1B = tuple(range(1, 17))  # all sixteen 1b fields
K21 = ("kaust21ng1", "kaust21ng2") + tuple(f"kaust21g{i:02d}" for i in range(1, 17))
# Second KAUST competition, sub-competitions 1b and 3b (the large versions of 1a and 3a: 900,000 / 450,000 training points):
# Supporting Information only, default configurations only (protocol.yaml supplementary_leaderboards). 3b enters with the
# other variable as covariate (the full-information keys kaust3b<k>z<v>f, as on 3a).
KAUST_B = ("kaust1b1", "kaust1b2") + tuple(f"kaust3b{k}z{v}" for k in (1, 2, 3) for v in (1, 2))
NO_COV = ("heaton", "heatonsim", "sic2004", "sic2004e", "sic97n") + KAUST + K21 + KAUST_B  # no covariates: linear drift in the coordinates
# Full-information versions (same information as the original participants): SIC2004 with the ten earlier days at the
# 200 stations, summarised by their mean; KAUST 3a with the other variable of the pair. The extra information enters
# as one covariate "aux", kriged leave-one-out at the training locations and kriged from all training locations at the
# test locations, so it has the same nature in fitting, inner cross-validation and prediction. Test values are not used.
FULL = {"sic2004f": "sic2004", "sic2004ef": "sic2004e", "kaust3a1z1f": "kaust3a1z1", "kaust3a1z2f": "kaust3a1z2",
        "kaust3a2z1f": "kaust3a2z1", "kaust3a2z2f": "kaust3a2z2"}
FULL.update({f"{_b}f": _b for _b in KAUST_B if _b.startswith("kaust3b")})


# Versions WITHOUT a covariate the base dataset has: SIC97 without station elevation (sic97n). On SIC97 elevation is
# optional like the extra information above: per entrant, inner CV chooses between the runs with it (sic97) and without.
WITHOUT = {"sic97n": "sic97"}


def base(ds):
    """Dataset whose data, leaderboard and configurations a full-information or covariate-free version shares."""
    return FULL.get(ds, WITHOUT.get(ds, ds))
HERE = os.path.dirname(os.path.abspath(__file__))
LARGE, NMAX = 1000, 64
DATASET = "sic97"


def set_dataset(name):
    global DATASET, _GRAPH
    DATASET, _GRAPH = name, None


def load(name):
    """Returns (observations, prediction grid or None) with x, y and lz columns."""
    if name in WITHOUT:
        return load(WITHOUT[name])
    if name in FULL:
        d, g = load(FULL[name])
        d["aux_raw"] = _aux_raw(name, d)  # observed at the training locations only (NaN at the test locations)
        return d, g
    C = f"{HERE}/data/classic"
    if name == "sic97":  # official split kept in column "split": 100 training + 367 test daily rainfall (1/10 mm), km
        d = pd.concat([pd.read_csv(f"{C}/sic97_train.csv").assign(split="train"),
                       pd.read_csv(f"{C}/sic97_test.csv").assign(split="test")], ignore_index=True)
        d["lz"] = d["rain"].astype(float)
        d["alt"] = d["altitude"] / 1000.0  # station elevation (km), the optional covariate
        return d, None
    if name in ("heaton", "heatonsim"):  # Heaton et al. (2019, JABES): MODIS land-surface temperature, 2016-08-04, and
        # their simulated dataset (a Gaussian process on the same grid, with the same released mask; data/heaton_sim)
        f = "heaton/all_sat_temps.csv" if name == "heaton" else "heaton_sim/all_sim_temps.csv"
        h = pd.read_csv(f"{HERE}/data/{f}").dropna(subset=["TrueTemp"]).reset_index(drop=True)
        d = pd.DataFrame({"lon": h.Lon, "lat": h.Lat, "lz": h.TrueTemp})
        d["x"] = (h.Lon + 93.6) * np.cos(np.radians(35.7)) * 111.32  # km
        d["y"] = (h.Lat - 35.7) * 110.57
        d["split"] = np.where(h.MaskTemp.notna(), "train", "test")  # competition split: 105,569 / 42,740
        return d, None
    if name in K21:  # 1st KAUST competition (Huang et al. 2021); unit square -> x100 as for the 2nd
        tag = {"ng1": "2a_NG1", "ng2": "2a_NG2"}.get(name[7:], f"1b_G{name[8:]}")
        tr, te = (pd.read_csv(f"{HERE}/data/kaust2021/{tag}_{k}.csv") for k in ("train", "test"))
        d = pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)
        d["x"], d["y"], d["lz"] = 100 * d.x, 100 * d.y, d["values"].astype(float)
        return d[["x", "y", "lz", "split"]], None
    if name.startswith("kaust"):  # 2nd KAUST competition (Abdulah et al. 2022), spatial sub-competitions 1a, 3a (and 1b, 3b)
        Kd, tag = f"{HERE}/data/kaust", name[5:]  # 1a1, 1a2, 3a1z1, ..., 1b1, 1b2, 3b1z1, ..., 3b3z2; unit square -> x100
        sub, k = tag[:2], int(tag[2])
        tr, te = pd.read_csv(f"{Kd}/{sub}_{k}_train.csv"), pd.read_csv(f"{Kd}/{sub}_{k}_test.csv")
        sol = pd.read_csv(f"{Kd}/{sub}-solutions.csv")
        if sub in ("1a", "1b"):
            tr["lz"], te["lz"] = tr.z, sol[f"z{k}"].to_numpy()
        else:  # bivariate: each variable predicted on its own; solution columns (z1, z2) per dataset k
            v = int(tag[4]); tr["lz"], te["lz"] = tr[f"z{v}"], sol[f"z{2 * (k - 1) + v}"].to_numpy()
        d = pd.concat([tr[["x", "y", "lz"]].assign(split="train"), te[["x", "y"]].assign(lz=te["lz"], split="test")], ignore_index=True)
        d["x"], d["y"] = 100 * d.x, 100 * d.y
        return d, None
    if name in ("sic2004", "sic2004e"):  # SIC2004 (Dubois & Galmarini 2005): gamma dose rate (nSv/h), Germany
        C4 = f"{HERE}/data/sic2004"  # 200 stations given on the test day -> 808 stations to predict; m -> km
        col = "dayx" if name == "sic2004" else "joker"  # routine day, or the emergency scenario with a simulated release
        tr, te = pd.read_csv(f"{C4}/sic_val.csv"), pd.read_csv(f"{C4}/sic_test.csv")
        d = pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)
        d["x"], d["y"], d["lz"] = d.x / 1000.0, d.y / 1000.0, d[col].astype(float)
        return d, None
    raise ValueError(f"unknown dataset {name!r}")


def _ok_nb(coords, z, coords0, nb, vgm):
    """Ordinary kriging of z at coords0 from the given neighbour indices nb (n0, k)."""
    k = nb.shape[1]; out = np.empty(len(coords0))
    for a in range(0, len(coords0), 1000):
        idx = nb[a:a + 1000]; m = len(idx); Cn = coords[idx]
        A = np.ones((m, k + 1, k + 1)); A[:, k, k] = 0
        A[:, :k, :k] = sph(np.linalg.norm(Cn[:, :, None] - Cn[:, None], axis=-1), *vgm) + 1e-9 * np.eye(k)
        B = np.ones((m, k + 1)); B[:, :k] = sph(np.linalg.norm(Cn - coords0[a:a + m, None], axis=-1), *vgm)
        W = np.linalg.solve(A, B[..., None])[..., 0]
        out[a:a + m] = (W[:, :k] * z[idx]).sum(1)
    return out


def _loo_krige(Ctr, v, Cte):
    """v observed at Ctr: leave-one-out ordinary-kriging prediction at each training location, and the prediction
    from all training locations at Cte (spherical variogram, NMAX nearest neighbours)."""
    vgm = fit_variogram(Ctr, v)[0]
    k = min(NMAX, len(Ctr) - 1); T = cKDTree(Ctr)
    _, nb = T.query(Ctr, k=k + 1)
    self_ = np.arange(len(Ctr))[:, None]
    nb_loo = np.array([r[r != i][:k] for r, i in zip(nb, self_[:, 0])])
    _, nb0 = T.query(Cte, k=k)
    return _ok_nb(Ctr, v, Ctr, nb_loo, vgm), _ok_nb(Ctr, v, Cte, nb0, vgm)


def _aux_raw(name, d):
    tr = (d["split"] == "train").to_numpy()
    if name.startswith("sic2004"):  # mean of the ten earlier days at the 200 stations (same stations as the test day)
        p = pd.read_csv(f"{HERE}/data/sic2004/sic_train.csv").set_index("record")
        v = p.loc[d.loc[tr, "record"].to_numpy(), [f"day{i:02d}" for i in range(1, 11)]].mean(1).to_numpy()
    else:  # KAUST 3a: the other variable of the pair at the training locations
        tag = name[5:-1]; k, own = int(tag[2]), int(tag[4])
        t = pd.read_csv(f"{HERE}/data/kaust/3a_{k}_train.csv")
        assert np.allclose(100 * t.x.to_numpy(), d.loc[tr, "x"].to_numpy())
        v = t[f"z{3 - own}"].to_numpy(float)
    out = np.full(len(d), np.nan); out[tr] = v
    return out


# The covariate "aux" is rebuilt from the data each model is FITTED on (_set_aux_ref, called by every fit), never from
# rows it is asked to predict: leave-one-out kriging at the fitting rows, kriging from the fitting rows elsewhere. So in
# inner cross-validation the held-out rows' own extra information is not used, exactly as at the real test locations,
# which have none. (Building it once from all training rows leaks: the held-out stations' earlier days are almost their
# test-day values, and they entered their neighbours' covariate.)
_AUX = {"key": None}


def _set_aux_ref(d):
    if "aux_raw" not in d: return
    v = d["aux_raw"].to_numpy(float); ok = ~np.isnan(v)
    C = xy(d)[ok]; key = (len(C), float(C.sum()), float(v[ok].sum()))
    if _AUX["key"] == key: return
    global _GRAPH
    loo, _ = _loo_krige(C, v[ok], C[:1])
    _AUX.update(key=key, C=C, v=v[ok], loo={(a, b): x for (a, b), x in zip(map(tuple, C), loo)}, vgm=fit_variogram(C, v[ok])[0],
                tree=cKDTree(C))
    _GRAPH = None  # graph features depend on the reference


def _aux_of(df):
    assert _AUX["key"] is not None, "aux: no fitting reference set"
    c = xy(df); out = np.empty(len(c)); new = []
    for i, t in enumerate(map(tuple, c)):
        if t in _AUX["loo"]: out[i] = _AUX["loo"][t]
        else: new.append(i)
    if new:
        k = min(NMAX, len(_AUX["C"])); _, nb = _AUX["tree"].query(c[new], k=k)
        out[new] = _ok_nb(_AUX["C"], _AUX["v"], c[new], nb, _AUX["vgm"])
    return out


def trend_matrix(df, levels=None):
    """Drift / trend design: intercept and linear drift in the coordinates (datasets without covariates), plus the
    full-information covariate where it exists; SIC97: intercept and station elevation."""
    if DATASET in FULL:  # linear drift in the coordinates + the full-information covariate
        return np.column_stack([np.ones(len(df)), xy(df) / 100.0, _aux_of(df)]), {}
    if DATASET in NO_COV:
        scale = 100.0  # fixed units, not data-dependent
        return np.column_stack([np.ones(len(df)), xy(df) / scale]), {}
    if DATASET == "sic97":
        return np.column_stack([np.ones(len(df)), df["alt"].to_numpy(float)]), {}
    raise ValueError(f"no trend design for dataset {DATASET!r}")


def covariates(df):
    """Covariates of the current dataset (none on the leaderboards without covariates, where the models'
    '+ covariates' variants reduce to coordinates only)."""
    if DATASET in NO_COV:
        return np.zeros((len(df), 0))
    if DATASET in FULL:
        return _aux_of(df)[:, None]
    if DATASET == "sic97":
        return trend_matrix(df)[0][:, 1:]
    raise ValueError(f"no covariates defined for dataset {DATASET!r}")


def xy(df):
    return df[["x", "y"]].to_numpy(float)


# ---------------------------------------------------------------- variogram
def sph(h, nug, psill, rng, model="sph"):
    """Variogram with nugget; rng is the (practical) range. model: sph (default), exp, gau, mat (Matern 3/2)."""
    if model == "sph":
        r = np.clip(h / rng, 0, 1); s = 1.5 * r - 0.5 * r**3
    elif model == "exp":
        s = 1 - np.exp(-3 * h / rng)
    elif model == "gau":
        s = 1 - np.exp(-3 * (h / rng) ** 2)
    else:  # Matern nu = 3/2 with practical range ~ rng
        a = np.sqrt(3) * 4.75 * h / (np.sqrt(3) * rng); s = 1 - (1 + a) * np.exp(-a)
    g = nug + psill * s
    return np.where(h > 0, g, 0.0)


def fit_variogram(coords, z, n_lags=15, model="sph", cutoff_frac=1 / 3):
    """gstat-style: cutoff = diag/3, 15 lags, WLS fit with N_j/h_j^2 weights.
    Large n: 3,000-point subsample and a fixed cutoff (fit_variogram_large)."""
    cutoff = np.hypot(*np.ptp(coords, 0)) * cutoff_frac
    if len(z) > LARGE:
        return fit_variogram_large(coords, z, model=model)
    D = cdist(coords, coords)
    iu = np.triu_indices(len(z), 1)
    d, sq = D[iu], 0.5 * (z[iu[0]] - z[iu[1]]) ** 2
    edges = np.linspace(0, cutoff, n_lags + 1)
    h, g, n = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (d > a) & (d <= b)
        if m.sum() > 0:
            h.append(d[m].mean()); g.append(sq[m].mean()); n.append(m.sum())
    h, g, n = map(np.array, (h, g, n))
    w = np.sqrt(n / h**2)
    x0 = [g.min() * 0.5, g.max() - g.min() * 0.5, cutoff / 2]
    res = least_squares(lambda p: w * (sph(h, *p, model) - g), x0,
                        bounds=([0, 1e-6, cutoff / 100], [g.max(), 3 * g.max(), 3 * cutoff]))
    return (tuple(res.x) if model == "sph" else (*res.x, model)), (h, g, n)


def fit_variogram_large(coords, z, split=3.2, cutoff=60.0, model="sph"):
    """Dense data (MODIS, KAUST): log-spaced lags; every pair closer than
    `split` km from the full data, longer lags from a 3,000-point subsample."""
    edges = np.r_[0.025 * 2.0 ** np.arange(8), 6.4, 12.8, 25.6, cutoff]
    pr = cKDTree(coords).query_pairs(split, output_type="ndarray")
    d1 = np.linalg.norm(coords[pr[:, 0]] - coords[pr[:, 1]], axis=1)
    s1 = 0.5 * (z[pr[:, 0]] - z[pr[:, 1]]) ** 2
    i = np.random.default_rng(0).choice(len(z), 3000, replace=False)
    iu = np.triu_indices(3000, 1)
    d2 = cdist(coords[i], coords[i])[iu]
    s2 = 0.5 * (z[i][iu[0]] - z[i][iu[1]]) ** 2
    h, g, n = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        d, sq = (d1, s1) if b <= split else (d2, s2)
        m = (d > a) & (d <= b)
        if m.sum() > 30:
            h.append(d[m].mean()); g.append(sq[m].mean()); n.append(m.sum())
    h, g, n = map(np.array, (h, g, n))
    w = np.sqrt(np.minimum(n, 5000) / h**2)
    x0 = [g.min() * 0.8, g.max() - g.min() * 0.8, 5.0]
    res = least_squares(lambda p: w * (sph(h, *p, model) - g), x0,
                        bounds=([0, 1e-6, 0.05], [g.max(), 3 * g.max(), 3 * cutoff]))
    return (tuple(res.x) if model == "sph" else (*res.x, model)), (h, g, n)


def kriging(coords, z, F, coords0, F0, vgm, nmax=NMAX):
    """Universal kriging (gamma form). F = ones -> ordinary kriging.
    Global system for small n; NMAX-nearest-neighbour local systems otherwise."""
    if len(z) > LARGE:
        return local_kriging(coords, z, F, coords0, F0, vgm, k=nmax)
    n, p = F.shape
    G = sph(cdist(coords, coords), *vgm)
    A = np.zeros((n + p, n + p))
    A[:n, :n], A[:n, n:], A[n:, :n] = G, F, F.T
    B = np.vstack([sph(cdist(coords, coords0), *vgm), F0.T])
    W = np.linalg.lstsq(A, B, rcond=None)[0]
    mean = W[:n].T @ z
    var = np.einsum("ij,ij->j", W, B)
    return mean, np.maximum(var, 1e-9)


def local_kriging(coords, z, F, coords0, F0, vgm, k=NMAX, chunk=1000):
    _, nb = cKDTree(coords).query(coords0, k=k)
    p = F.shape[1]
    mean, var = np.empty(len(coords0)), np.empty(len(coords0))
    for a in range(0, len(coords0), chunk):
        idx = nb[a:a + chunk]; m = len(idx)
        Cn = coords[idx]                                            # (m,k,2)
        G = sph(np.linalg.norm(Cn[:, :, None] - Cn[:, None], axis=-1), *vgm)
        A = np.zeros((m, k + p, k + p))
        A[:, :k, :k] = G + 1e-9 * np.eye(k)
        A[:, :k, k:] = F[idx]; A[:, k:, :k] = F[idx].transpose(0, 2, 1)
        B = np.concatenate([sph(np.linalg.norm(Cn - coords0[a:a + m, None], axis=-1), *vgm),
                            F0[a:a + m]], 1)                       # (m,k+p)
        try:
            W = np.linalg.solve(A, B[..., None])[..., 0]
        except np.linalg.LinAlgError:
            W = (np.linalg.pinv(A) @ B[..., None])[..., 0]
        mean[a:a + m] = (W[:, :k] * z[idx]).sum(1)
        var[a:a + m] = (W * B).sum(1)
    return mean, np.maximum(var, 1e-9)


def drop_constant(F, F0):
    keep = np.r_[True, F[:, 1:].std(0) > 0]
    return F[:, keep], F0[:, keep]


# ---------------------------------------------------------------- models
class IDW:
    name, family = "IDW (p=2)", "Deterministic"
    power, k_large = 2.0, 32
    def fit(self, d):
        self.c, self.z = xy(d), d["lz"].to_numpy(); return self
    def predict(self, d):
        if len(self.z) > LARGE:  # k nearest neighbours
            D, nb = cKDTree(self.c).query(xy(d), k=self.k_large)
            w = np.maximum(D, 1e-6) ** -self.power
            return (w * self.z[nb]).sum(1) / w.sum(1), None
        D = np.maximum(cdist(xy(d), self.c), 1e-6)
        w = D ** -self.power
        return (w @ self.z) / w.sum(1), None


class LinearTrend:
    name, family = "Linear trend only", "Regression"
    def fit(self, d):
        F, self.lev = trend_matrix(d)
        self.b = np.linalg.lstsq(F, d["lz"].to_numpy(), rcond=None)[0]
        r = d["lz"].to_numpy() - F @ self.b
        self.s2 = r.var(ddof=F.shape[1])
        return self
    def predict(self, d):
        F0, _ = trend_matrix(d, self.lev)
        return F0 @ self.b, np.full(len(d), self.s2)


class _VgmHP:
    """Tunable variogram settings shared by the kriging models (defaults = gstat-style, spherical)."""
    vmodel, n_lags, cutoff_frac, nmax = "sph", 15, 1 / 3, NMAX
    def _vgm(self, c, z):
        return fit_variogram(c, z, n_lags=self.n_lags, model=self.vmodel, cutoff_frac=self.cutoff_frac)[0]


class OrdinaryKriging(_VgmHP):
    name, family = "Ordinary kriging", "Geostatistics"
    def fit(self, d):
        self.c, self.z = xy(d), d["lz"].to_numpy()
        self.vgm = self._vgm(self.c, self.z); return self
    def predict(self, d):
        return kriging(self.c, self.z, np.ones((len(self.z), 1)),
                       xy(d), np.ones((len(d), 1)), self.vgm, self.nmax)


class RegressionKriging(_VgmHP):
    """Trend (OLS on sqrt(dist), ffreq, soil) + ordinary kriging of residuals."""
    name, family = "Trend + OK (regression kriging)", "Geostatistics"
    def fit(self, d):
        self.trend = LinearTrend().fit(d)
        self.c = xy(d)
        self.r = d["lz"].to_numpy() - self.trend.predict(d)[0]
        self.vgm = self._vgm(self.c, self.r); return self
    def predict(self, d):
        m, v = kriging(self.c, self.r, np.ones((len(self.r), 1)),
                       xy(d), np.ones((len(d), 1)), self.vgm, self.nmax)
        return self.trend.predict(d)[0] + m, v


class UniversalKriging(_VgmHP):
    """Kriging with external drift: trend + residual field estimated jointly."""
    name, family = "Universal kriging (KED)", "Geostatistics"
    def fit(self, d):
        self.F, self.lev = trend_matrix(d)
        self.c, self.z = xy(d), d["lz"].to_numpy()
        b = np.linalg.lstsq(self.F, self.z, rcond=None)[0]
        self.vgm = self._vgm(self.c, self.z - self.F @ b); return self
    def predict(self, d):
        F0, _ = trend_matrix(d, self.lev)
        F, F0 = drop_constant(self.F, F0)
        return kriging(self.c, self.z, F, xy(d), F0, self.vgm, self.nmax)


class GaussianProcess:
    """GP with ARD Matern-3/2 on (x, y, covariates) + nugget, ML-II hyperparams.
    Large n: hyperparameters from a 1,000-point subsample, then each prediction
    conditions on its 128 nearest neighbours in the ARD-scaled input space."""
    name, family = "Gaussian process (ARD Matern)", "Geostatistics"
    nu, n_sub, k_nn = 1.5, 1000, 128
    def _X(self, d):
        return (np.column_stack([xy(d), covariates(d)]) - self.mu) / self.sd
    def fit(self, d):
        X = np.column_stack([xy(d), covariates(d)])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        z = d["lz"].to_numpy(); self.zm, self.zs = z.mean(), z.std()
        k = C(1.0) * Matern(length_scale=np.ones(X.shape[1]), nu=self.nu,
                            length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(0.1)
        Xs, ys = self._X(d), (z - self.zm) / self.zs
        self.large = len(z) > LARGE
        sub = np.random.default_rng(0).choice(len(z), min(self.n_sub, len(z)), replace=False) if self.large else slice(None)
        self.gp = GaussianProcessRegressor(k, normalize_y=False, random_state=0,
                                           n_restarts_optimizer=0 if self.large else 2)
        self.gp.fit(Xs[sub], ys[sub])
        self.Xtr, self.ytr = Xs, ys
        return self
    def predict(self, d):
        if not self.large:
            m, s = self.gp.predict(self._X(d), return_std=True)
            return m * self.zs + self.zm, (s * self.zs) ** 2
        kern, noise = self.gp.kernel_.k1, self.gp.kernel_.k2.noise_level
        ls = self.gp.kernel_.k1.k2.length_scale
        X0 = self._X(d)
        _, nb = cKDTree(self.Xtr / ls).query(X0 / ls, k=self.k_nn)
        m, v = np.empty(len(X0)), np.empty(len(X0))
        for i, idx in enumerate(nb):
            Xn = self.Xtr[idx]
            K = kern(Xn) + noise * np.eye(len(idx))
            ks = kern(X0[i:i + 1], Xn)[0]
            L = np.linalg.cholesky(K)
            a = np.linalg.solve(L, ks)
            m[i] = a @ np.linalg.solve(L, self.ytr[idx])
            v[i] = kern.diag(X0[i:i + 1])[0] + noise - a @ a
        return m * self.zs + self.zm, np.maximum(v, 1e-9) * self.zs ** 2


QLEVELS = np.round(np.arange(0.05, 0.951, 0.05), 2)  # 19 predictive quantiles stored per point


def qrf(rf, Xtr, ytr, Xte, levels=QLEVELS):
    """Quantile regression forest (Meinshausen 2006): weight each training point by
    1/leaf size in every tree whose leaf it shares with the test point, average over
    trees, then read weighted quantiles. Returns (var, quantiles)."""
    from scipy import sparse
    Ltr, Lte = rf.apply(Xtr), rf.apply(Xte)
    n, m = len(Xtr), len(Xte)
    W = sparse.csr_matrix((m, n))
    for t in range(Ltr.shape[1]):
        u, inv = np.unique(Ltr[:, t], return_inverse=True)
        size = np.bincount(inv)
        B = sparse.csr_matrix((1.0 / size[inv], (np.arange(n), inv)), shape=(n, len(u)))
        A = sparse.csr_matrix((np.ones(m), (np.arange(m), np.searchsorted(u, Lte[:, t]))), shape=(m, len(u)))
        W = W + A @ B.T
    W = (W / Ltr.shape[1]).tocsr()
    Q, var = np.empty((m, len(levels))), np.empty(m)
    for i in range(m):
        a, b = W.indptr[i], W.indptr[i + 1]
        yi, wi = ytr[W.indices[a:b]], W.data[a:b]
        o = np.argsort(yi); yi, wi = yi[o], wi[o]
        cw = np.cumsum(wi) / wi.sum()
        Q[i] = yi[np.minimum(np.searchsorted(cw, levels), len(yi) - 1)]
        mu = np.sum(wi * yi) / wi.sum(); var[i] = np.sum(wi * (yi - mu) ** 2) / wi.sum()
    return np.maximum(var, 1e-9), Q


def n_trees(d):
    return 500 if len(d) <= LARGE else 200


class RandomForest:
    name, family = "Random forest (x, y + covariates)", "Machine learning"
    min_leaf, max_feat, tree_mult = 2, 0.5, 1.0
    def _X(self, d):
        return np.column_stack([xy(d), covariates(d)])
    def fit(self, d):
        self.rf = RandomForestRegressor(int(n_trees(d) * self.tree_mult), min_samples_leaf=self.min_leaf, max_features=self.max_feat,
                                        random_state=0, n_jobs=1)
        self.Xtr, self.ytr = self._X(d), d["lz"].to_numpy()
        self.rf.fit(self.Xtr, self.ytr); return self
    def predict(self, d):
        X = self._X(d)
        return (self.rf.predict(X), *qrf(self.rf, self.Xtr, self.ytr, X))


class RFsp:
    """Hengl et al. (2018): buffer distances to every training point as features.
    Large n: distances to 100 k-means centres of the training locations instead."""
    name, family = "RFsp (buffer distances + covariates)", "Machine learning"
    min_leaf, max_feat, tree_mult, n_ref = 2, 0.33, 1.0, 100
    def _X(self, d):
        return np.column_stack([cdist(xy(d), self.c), covariates(d)])
    def fit(self, d):
        self.c = xy(d)
        if len(d) > LARGE:
            from sklearn.cluster import KMeans
            self.c = KMeans(self.n_ref, n_init=3, random_state=0).fit(self.c).cluster_centers_
        self.rf = RandomForestRegressor(int(n_trees(d) * self.tree_mult), min_samples_leaf=self.min_leaf, max_features=self.max_feat,
                                        random_state=0, n_jobs=1)
        self.Xtr, self.ytr = self._X(d), d["lz"].to_numpy()
        self.rf.fit(self.Xtr, self.ytr); return self
    def predict(self, d):
        X = self._X(d)
        return (self.rf.predict(X), *qrf(self.rf, self.Xtr, self.ytr, X))


class RFResidualKriging:
    """Random forest trend + ordinary kriging of the out-of-bag residuals."""
    name, family = "RF + residual kriging", "Hybrid"
    min_leaf, max_feat, tree_mult, vmodel = 2, 0.5, 1.0, "sph"
    def fit(self, d):
        self.rf = RandomForestRegressor(int(n_trees(d) * self.tree_mult), min_samples_leaf=self.min_leaf, max_features=self.max_feat,
                                        oob_score=True, random_state=0, n_jobs=1)
        X = np.column_stack([xy(d), covariates(d)])
        self.rf.fit(X, d["lz"])
        self.c = xy(d)
        self.r = d["lz"].to_numpy() - self.rf.oob_prediction_
        self.vgm, _ = fit_variogram(self.c, self.r, model=self.vmodel); return self
    def predict(self, d):
        X = np.column_stack([xy(d), covariates(d)])
        m, v = kriging(self.c, self.r, np.ones((len(self.r), 1)),
                       xy(d), np.ones((len(d), 1)), self.vgm)
        return self.rf.predict(X) + m, v


# ---------------------------------------------------------------- neural nets
def wendland_basis(coords, knots, theta):
    d = cdist(coords, knots) / theta
    return np.where(d < 1, (1 - d) ** 6 * (35 * d**2 + 18 * d + 3) / 3, 0.0)


class _TorchMLP:
    """Small MLP ensemble, full-batch Adam, early stopping on an inner holdout.

    Each member uses a different random validation split; the ensemble mean is the
    prediction. Native uncertainty = spread across members (epistemic) + the
    members' mean validation MSE (noise), as a Gaussian.
    """
    hidden, dropout, wd, lr, epochs, patience, members = (64, 64, 32), 0.1, 1e-3, 3e-3, 3000, 40, 5
    lr_large, batch_large = 1e-3, 512  # mini-batch path (n > LARGE)
    use_cov = False
    detrend = False  # True: fit the OLS trend first, network learns the residual field

    def features(self, d):  # override
        raise NotImplementedError

    def prep(self, d):  # override when features need fitted state
        pass

    def fit(self, d):
        import torch
        torch.set_num_threads(1)
        self.prep(d)
        X = self.features(d)
        self.mu, sd = X.mean(0), X.std(0)
        self.sd = np.where(sd < 1e-3, 1.0, sd)
        nb = getattr(self, "n_basis", 0)  # RBF basis is already in [0, 1]: leave unscaled,
        self.mu[:nb], self.sd[:nb] = 0.0, 1.0  # as in DeepKriging (avoids blow-up off-support)
        X = (X - self.mu) / self.sd
        z = d["lz"].to_numpy()
        if self.detrend:
            self.trend = LinearTrend().fit(d)
            z = z - self.trend.predict(d)[0]
        self.zm, self.zs = z.mean(), z.std()
        y = (z - self.zm) / self.zs
        self.noise = []
        if len(y) > LARGE:
            return self._fit_minibatch(X, y)
        self.nets = []
        rng = np.random.default_rng(0)
        for m in range(self.members):
            torch.manual_seed(m)
            idx = rng.permutation(len(y)); nv = max(10, int(0.15 * len(y)))
            va, tr = idx[:nv], idx[nv:]
            net = self._net(X.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            Xt, yt = torch.tensor(X[tr], dtype=torch.float32), torch.tensor(y[tr], dtype=torch.float32)
            Xv, yv = torch.tensor(X[va], dtype=torch.float32), torch.tensor(y[va], dtype=torch.float32)
            best, best_state, wait = np.inf, None, 0
            for ep in range(self.epochs):
                net.train(); opt.zero_grad()
                loss = ((net(Xt).squeeze(-1) - yt) ** 2).mean()
                loss.backward(); opt.step()
                if ep % 5:
                    continue
                net.eval()
                with torch.no_grad():
                    vl = ((net(Xv).squeeze(-1) - yv) ** 2).mean().item()
                if vl < best - 1e-5:
                    best, wait = vl, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    wait += 1
                    if wait > self.patience:
                        break
            net.load_state_dict(best_state); net.eval()
            self.nets.append(net); self.noise.append(best)
        return self

    def _fit_minibatch(self, X, y, batch=None, epochs=300, patience=15):
        """Large n: mini-batch AdamW, 10% inner validation, same ensemble size."""
        import torch
        batch = batch or self.batch_large
        self.nets = []
        rng = np.random.default_rng(0)
        Xa, ya = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        for m in range(self.members):
            torch.manual_seed(m)
            idx = rng.permutation(len(y)); nv = int(0.1 * len(y))
            va, tr = torch.tensor(idx[:nv]), torch.tensor(idx[nv:])
            net = self._net(X.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr_large, weight_decay=self.wd)
            best, best_state, wait = np.inf, None, 0
            for ep in range(epochs):
                net.train()
                for b in tr[torch.randperm(len(tr))].split(batch):
                    opt.zero_grad()
                    loss = ((net(Xa[b]).squeeze(-1) - ya[b]) ** 2).mean()
                    loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    vl = ((net(Xa[va]).squeeze(-1) - ya[va]) ** 2).mean().item()
                if vl < best - 1e-5:
                    best, wait = vl, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    wait += 1
                    if wait > patience:
                        break
            net.load_state_dict(best_state); net.eval()
            self.nets.append(net); self.noise.append(best)
        return self

    def _net(self, p):
        import torch.nn as nn
        layers, k = [], p
        for h in self.hidden:
            layers += [nn.Linear(k, h), nn.ReLU(), nn.Dropout(self.dropout)]; k = h
        layers.append(nn.Linear(k, 1))
        return nn.Sequential(*layers)

    def predict(self, d):
        import torch
        X = torch.tensor((self.features(d) - self.mu) / self.sd, dtype=torch.float32)
        with torch.no_grad():
            P = np.stack([n(X).squeeze(-1).numpy() for n in self.nets])
        out = P.mean(0) * self.zs + self.zm
        if self.detrend:
            out = out + self.trend.predict(d)[0]
        return out, (P.var(0) + np.mean(self.noise)) * self.zs ** 2


class CoordMLP(_TorchMLP):
    name, family = "Coordinate NN (x, y)", "Neural network"
    def features(self, d):
        return xy(d)


class CoordCovMLP(_TorchMLP):
    name, family = "Coordinate NN (x, y + covariates)", "Neural network"
    def features(self, d):
        return np.column_stack([xy(d), covariates(d)])


class _RBFFeatures(_TorchMLP):
    """Coarse multi-resolution Wendland RBF embedding (+ covariates): conditioning features of the
    generative models (diffusion, flow matching). Not DeepKriging (see the class below)."""
    dropout, wd = 0.2, 1e-2
    use_cov = True
    res_override = None  # tuning: explicit tuple of basis resolutions
    theta_mult = 2.5     # Wendland support = theta_mult x knot spacing

    @property
    def resolutions(self):
        if self.res_override is not None:
            return tuple(self.res_override)
        return (8, 16, 32) if base(DATASET) in ("heaton", "heatonsim") + KAUST + K21 + KAUST_B else (5, 10, 15)

    def prep(self, d):
        c = xy(d)
        lo, hi = c.min(0), c.max(0)
        self.knots, self.thetas = [], []
        for K in self.resolutions:
            gx, gy = np.linspace(lo[0], hi[0], K), np.linspace(lo[1], hi[1], K)
            kn = np.array(np.meshgrid(gx, gy)).reshape(2, -1).T
            self.knots.append(kn)
            self.thetas.append(self.theta_mult * max(gx[1] - gx[0], gy[1] - gy[0]))

    def features(self, d):
        B = [wendland_basis(xy(d), k, t) for k, t in zip(self.knots, self.thetas)]
        self.n_basis = sum(b.shape[1] for b in B)
        parts = B + ([covariates(d)] if self.use_cov else [])
        return np.column_stack(parts)


class MemberDone(Exception):
    """Raised in cluster mode (DK_ONLY) after the requested ensemble member is trained and saved."""


class _MultiOpt:
    def __init__(self, *opts): self.opts = opts
    def zero_grad(self): [o.zero_grad() for o in self.opts]
    def step(self): [o.step() for o in self.opts]


def dk_basis(coords, lo, hi, levels):
    """Sparse multi-resolution Wendland basis of Chen et al.: level h has (9*2^(h-1)+1)^2 knots on the
    bounding box, theta = 2.5 x knot spacing. Returns a CSR matrix (n x K)."""
    from scipy import sparse
    from scipy.spatial import cKDTree
    blocks = []
    for h in range(1, levels + 1):
        m = 9 * 2 ** (h - 1) + 1
        gx, gy = np.linspace(lo[0], hi[0], m), np.linspace(lo[1], hi[1], m)
        kn = np.array(np.meshgrid(gx, gy)).reshape(2, -1).T
        theta = 2.5 * max(gx[1] - gx[0], gy[1] - gy[0])
        pairs = cKDTree(coords).sparse_distance_matrix(cKDTree(kn), theta, output_type="coo_matrix")
        d = pairs.data / theta
        v = (1 - d) ** 6 * (35 * d ** 2 + 18 * d + 3) / 3
        blocks.append(sparse.csr_matrix((v, (pairs.row, pairs.col)), shape=(len(coords), len(kn))))
        # (exact zeros at distance 0 are impossible: phi(0) = 1)
    return sparse.hstack(blocks).tocsr()


class DeepKrigingPaper(_TorchMLP):
    """DeepKriging (Chen, Li, Reich & Sun, Statistica Sinica 2024), default setting of their Supplement S2:
    multi-resolution Wendland embedding with H = 1 + ceil(log2(sqrt(N)/10)) levels (clipped to 3-5) of
    (9 * 2^(h-1) + 1)^2 knots, all-zero basis columns removed, min-max scaled covariates; network
    Dense(100, ReLU) - Dropout(0.5) - BatchNorm - Dense(100, ReLU) - Dropout(0.5) - Dense(100, ReLU) -
    BatchNorm - Dense(1); Adam, MSE, 200 epochs, batch size 64. The basis is sparse (compact support), so
    the first layer is a sparse-dense product. Native uncertainty: a 5-network ensemble (members differ
    in initialisation and in a 10% validation split used to keep the best epoch), as for the other NNs."""
    name, family = "DeepKriging, paper default (basis + covariates)", "Neural network"
    use_cov, detrend = True, False
    width, depth, dropout, lr, epochs, batch, members = 100, 3, 0.5, 1e-3, 200, 64, 5
    min_levels, max_levels = 3, 5

    def _levels(self, n):
        return int(np.clip(1 + np.ceil(np.log2(np.sqrt(n) / 10)), self.min_levels, self.max_levels))

    def _design(self, d):
        from scipy import sparse
        B = dk_basis(xy(d), self.lo, self.hi, self.H)[:, self.keep]
        if self.use_cov:
            X = covariates(d)
            if X.shape[1]:
                X = np.clip((X - self.xmin) / self.xrng, -1, 2)
                B = sparse.hstack([B, sparse.csr_matrix(X)]).tocsr()
        return B

    def _padded(self, Bd):
        """CSR basis -> padded (index, weight) arrays for an EmbeddingBag; padding points to a zero-weight slot."""
        import torch
        nnz = np.diff(Bd.indptr); m = max(1, int(nnz.max()))
        idx = np.full((Bd.shape[0], m), Bd.shape[1], dtype=np.int64); w = np.zeros((Bd.shape[0], m), dtype=np.float32)
        r = np.repeat(np.arange(Bd.shape[0]), nnz); c = np.arange(len(Bd.indices)) - np.repeat(Bd.indptr[:-1], nnz)
        idx[r, c] = Bd.indices; w[r, c] = Bd.data
        return torch.tensor(idx), torch.tensor(w)

    def _net(self, p):
        import torch, torch.nn as nn
        outer = self
        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.emb = nn.EmbeddingBag(p + 1, outer.width, mode="sum", sparse=True)  # first layer on the sparse input
                with torch.no_grad():
                    s.emb.weight.normal_(0, 0.5 * np.sqrt(2.0 / max(p, 1))); s.emb.weight[p].zero_()
                s.b0 = nn.Parameter(torch.zeros(outer.width))
                layers = [nn.ReLU(), nn.Dropout(outer.dropout), nn.BatchNorm1d(outer.width)]
                for k in range(1, outer.depth):
                    layers += [nn.Linear(outer.width, outer.width), nn.ReLU()]
                    layers += [nn.Dropout(outer.dropout)] if k < outer.depth - 1 else [nn.BatchNorm1d(outer.width)]
                layers += [nn.Linear(outer.width, 1)]
                s.body = nn.Sequential(*layers)
            def forward(s, idx, w):
                return s.body(s.emb(idx, per_sample_weights=w) + s.b0).squeeze(-1)
        return Net()

    def fit(self, d):
        import torch
        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 1)))
        c = xy(d); self.lo, self.hi = c.min(0), c.max(0)
        self.H = self._levels(len(d))
        B = dk_basis(c, self.lo, self.hi, self.H)
        self.keep = np.flatnonzero(np.asarray(B.getnnz(axis=0)) > 0)
        X = covariates(d)
        if self.use_cov and X.shape[1]:
            self.xmin, self.xrng = X.min(0), np.where(np.ptp(X, 0) > 0, np.ptp(X, 0), 1.0)
        Bd = self._design(d); self.p = Bd.shape[1]
        I, W = self._padded(Bd)
        z = d["lz"].to_numpy()
        if self.detrend:
            self.trend = LinearTrend().fit(d); z = z - self.trend.predict(d)[0]
        self.zm, self.zs = z.mean(), z.std()
        y = torch.tensor((z - self.zm) / self.zs, dtype=torch.float32)
        rng = np.random.default_rng(0)
        self.nets, self.noise = [], []
        ck = os.environ.get("DK_CKPT")  # optional per-member checkpoints (fits longer than one compute slot)
        for mbr in range(self.members):
            torch.manual_seed(mbr)
            idx = rng.permutation(len(y)); nv = max(10, int(0.1 * len(y)))
            va, tr = torch.tensor(idx[:nv]), idx[nv:]
            net = self._net(self.p)
            cf = f"{ck}.m{mbr}.pt" if ck else None
            only = os.environ.get("DK_ONLY")  # cluster mode: this process trains only member DK_ONLY
            if only is not None and int(only) != mbr:
                if not (cf and os.path.exists(cf)):
                    for _ in range(self.epochs): rng.permutation(tr)  # another job trains it; keep the random stream aligned
                    continue
            if cf and os.path.exists(cf):
                saved = torch.load(cf, weights_only=False)
                net.load_state_dict(saved["state"]); net.eval()
                self.nets.append(net); self.noise.append(saved["noise"])
                for _ in range(self.epochs): rng.permutation(tr)  # keep the random stream aligned with an uninterrupted fit
                continue
            # Adam; the (large, sparse-input) first layer uses its lazy sparse variant, updating only the rows hit by the batch
            opt = _MultiOpt(torch.optim.SparseAdam(list(net.emb.parameters()), lr=self.lr),
                            torch.optim.Adam([q for n_, q in net.named_parameters() if not n_.startswith("emb.")], lr=self.lr))
            best, state, ep0 = np.inf, None, 0
            pf = f"{cf}.partial" if cf else None  # mid-member checkpoint (a member can outlast one compute slot)
            if pf and os.path.exists(pf):
                sv = torch.load(pf, weights_only=False)
                net.load_state_dict(sv["net"]); [o.load_state_dict(d) for o, d in zip(opt.opts, sv["opt"])]
                best, state, ep0 = sv["best"], sv["state"], sv["ep"]; rng.bit_generator.state = sv["rng"]; torch.set_rng_state(sv["trng"])
            t_ck = time.time()
            for ep in range(ep0, self.epochs):
                if pf and time.time() - t_ck > 300:
                    torch.save({"net": net.state_dict(), "opt": [o.state_dict() for o in opt.opts], "best": best,
                                "state": state, "ep": ep, "rng": rng.bit_generator.state,
                                "trng": torch.get_rng_state()}, pf + ".tmp")
                    os.replace(pf + ".tmp", pf); t_ck = time.time()
                net.train()
                for b in np.array_split(rng.permutation(tr), max(1, len(tr) // self.batch)):
                    if len(b) < 2: continue
                    b = torch.tensor(b)
                    opt.zero_grad()
                    loss = ((net(I[b], W[b]) - y[b]) ** 2).mean()
                    loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    vl = ((net(I[va], W[va]) - y[va]) ** 2).mean().item()
                if vl < best:
                    best, state = vl, {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(state); net.eval()
            self.nets.append(net); self.noise.append(best)
            if cf:
                torch.save({"state": state, "noise": best}, cf)
                if os.path.exists(pf): os.remove(pf)
        if os.environ.get("DK_ONLY") is not None:
            raise MemberDone()
        return self

    def predict(self, d):
        import torch
        I, W = self._padded(self._design(d))
        with torch.no_grad():
            P = np.stack([np.concatenate([n(I[i:i + 20000], W[i:i + 20000]).numpy() for i in range(0, len(I), 20000)])
                          for n in self.nets])
        out = P.mean(0) * self.zs + self.zm
        if self.detrend:
            out = out + self.trend.predict(d)[0]
        return out, (P.var(0) + np.mean(self.noise)) * self.zs ** 2


class DeepKrigingPaperCoordsOnly(DeepKrigingPaper):
    name = "DeepKriging, paper default (basis only)"
    use_cov = False


class TrendDeepKrigingPaper(DeepKrigingPaperCoordsOnly):
    name = "Trend + DeepKriging, paper default (residuals)"
    detrend = True


class DeepKriging(_RBFFeatures):
    """DeepKriging-style model with a coarse basis (our earlier configuration): multi-resolution Wendland RBF
    embedding (5/10/15 knots per side; 8/16/32 on large data) + covariates, fed to the MLP ensemble."""
    name, family = "DeepKriging (RBF basis + covariates)", "Neural network"


class DeepKrigingCoordsOnly(DeepKriging):
    name = "DeepKriging (RBF basis only)"
    use_cov = False


class TrendCoordMLP(CoordMLP):
    name = "Trend + coordinate NN (residuals)"
    detrend = True


class TrendDeepKriging(DeepKrigingCoordsOnly):
    name = "Trend + DeepKriging (residuals)"
    detrend = True


ALL_MODELS = [IDW, LinearTrend, OrdinaryKriging, RegressionKriging, UniversalKriging,
              GaussianProcess, RandomForest, RFsp, RFResidualKriging,
              CoordMLP, CoordCovMLP, TrendCoordMLP, DeepKrigingCoordsOnly, DeepKriging,
              TrendDeepKriging, DeepKrigingPaperCoordsOnly, DeepKrigingPaper, TrendDeepKrigingPaper]


# ---------------------------------------------------------------- graph NN
_GRAPH = None


def build_graph():
    return knn_graph()


def _normalise(rows, cols, n):
    from scipy import sparse
    A = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    A = A + sparse.eye(n)
    dinv = 1 / np.sqrt(np.asarray(A.sum(1)).ravel())
    return (sparse.diags(dinv) @ A @ sparse.diags(dinv)).tocoo()


def knn_graph(k=8):
    """Symmetric k-NN graph over all locations, training and test (test nodes carry no labels)."""
    global _GRAPH
    if _GRAPH is None:
        d, _ = load(DATASET)
        C = xy(d)
        _, nb = cKDTree(C).query(C, k=k + 1)
        rows = np.repeat(np.arange(len(C)), k); cols = nb[:, 1:].ravel()
        Ahat = _normalise(np.r_[rows, cols], np.r_[cols, rows], len(C))
        _GRAPH = dict(Ahat=Ahat, X=np.column_stack([C, covariates(d)]),
                      lookup={(a, b): i for i, (a, b) in enumerate(C)})
    return _GRAPH


class GCN:
    """Graph convolutional network on the k-NN graph of all locations.

    Each layer: h <- h + ReLU(Â^s h W)  (s propagation hops per layer, so 4
    layers x 5 hops x 40 m ~ 800 m receptive field, about the variogram range).
    With label_input=True, known log(zinc) values enter as an extra node channel
    (value, mask). Training uses masked-label prediction: each step half of the
    training labels are hidden and the loss is computed on those, so the network
    learns to interpolate from neighbours rather than copy its input.
    """
    name, family = "GCN (node features only)", "Graph neural network"
    label_input = False
    hidden, layers, hops, dropout, wd, lr = 32, 4, 5, 0.1, 1e-3, 3e-3
    epochs, patience, members = 2000, 40, 3  # 3-network ensemble on both datasets (cost)

    def _nodes(self, d):
        L = self.G["lookup"]
        return np.array([L[(a, b)] for a, b in xy(d)])

    def _net(self, p):
        import torch, torch.nn as nn
        outer = self
        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.enc = nn.Sequential(nn.Linear(p, outer.hidden), nn.ReLU())
                s.convs = nn.ModuleList(nn.Linear(outer.hidden, outer.hidden) for _ in range(outer.layers))
                s.head = nn.Sequential(nn.Linear(outer.hidden + p, outer.hidden), nn.ReLU(),
                                       nn.Linear(outer.hidden, 1))
                s.drop = nn.Dropout(outer.dropout)
            def forward(s, X, A):
                h = s.enc(X)
                for conv in s.convs:
                    m = h
                    for _ in range(outer.hops):
                        m = torch.sparse.mm(A, m)
                    h = h + s.drop(torch.relu(conv(m)))
                return s.head(torch.cat([h, X], 1)).squeeze(-1)
        return Net()

    def _inputs(self, known_idx, known_y):
        import torch
        X = self.Xs.clone()
        if self.label_input:
            lab = torch.zeros(len(X), 2)
            lab[known_idx, 0] = known_y
            lab[known_idx, 1] = 1.0
            X = torch.cat([X, lab], 1)
        return X

    def fit(self, d):
        import torch
        torch.set_num_threads(1)
        self.G = build_graph()
        Ah = self.G["Ahat"]
        self.A = torch.sparse_coo_tensor(np.vstack([Ah.row, Ah.col]), Ah.data, Ah.shape,
                                         dtype=torch.float32, check_invariants=False).coalesce()
        X = self.G["X"]
        self.Xs = torch.tensor((X - X.mean(0)) / (X.std(0) + 1e-9), dtype=torch.float32)
        z = d["lz"].to_numpy(); self.zm, self.zs = z.mean(), z.std()
        self.tr_nodes = torch.tensor(self._nodes(d))
        self.tr_y = torch.tensor((z - self.zm) / self.zs, dtype=torch.float32)
        p = self.Xs.shape[1] + (2 if self.label_input else 0)
        rng = np.random.default_rng(0)
        self.nets, self.noise = [], []
        n = len(z)
        for mbr in range(self.members):
            torch.manual_seed(mbr)
            perm = rng.permutation(n); nv = max(10, int(0.15 * n))
            va, tr = torch.tensor(perm[:nv]), torch.tensor(perm[nv:])
            net = self._net(p)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            best, best_state, wait = np.inf, None, 0
            for ep in range(self.epochs):
                net.train(); opt.zero_grad()
                if self.label_input:  # hide a random half of the training labels
                    msk = torch.rand(len(tr)) < 0.5
                    vis, tgt = tr[~msk], tr[msk]
                else:
                    vis, tgt = tr[:0], tr
                out = net(self._inputs(self.tr_nodes[vis], self.tr_y[vis]), self.A)
                loss = ((out[self.tr_nodes[tgt]] - self.tr_y[tgt]) ** 2).mean()
                loss.backward(); opt.step()
                if ep % 5:
                    continue
                net.eval()
                with torch.no_grad():
                    vis = tr if self.label_input else tr[:0]
                    out = net(self._inputs(self.tr_nodes[vis], self.tr_y[vis]), self.A)
                    vl = ((out[self.tr_nodes[va]] - self.tr_y[va]) ** 2).mean().item()
                if vl < best - 1e-5:
                    best, wait = vl, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    wait += 1
                    if wait > self.patience:
                        break
            net.load_state_dict(best_state); net.eval()
            self.nets.append(net); self.noise.append(best)
        return self

    def predict(self, d):
        import torch
        idx = self._nodes(d)
        with torch.no_grad():
            Xin = self._inputs(self.tr_nodes, self.tr_y) if self.label_input else self._inputs(None, None)
            P = np.stack([n(Xin, self.A).numpy()[idx] for n in self.nets])
        return P.mean(0) * self.zs + self.zm, (P.var(0) + np.mean(self.noise)) * self.zs ** 2


class GCNLabel(GCN):
    name = "GCN + masked-label input"
    label_input = True


ALL_MODELS += [GCN, GCNLabel]


# ---------------------------------------------------------------- diffusion
class Diffusion(_RBFFeatures):
    """Conditional diffusion regression (DDPM over y given x, in the spirit of
    CARD, Han et al. 2022). Conditioning features = DeepKriging's RBF basis +
    covariates. A denoiser eps(y_t, t, x) is trained on the standardised target;
    prediction draws `samples` posterior samples by ancestral sampling and
    returns their mean and variance (so the model also yields intervals)."""
    name, family = "Diffusion (conditional DDPM)", "Neural network"
    T, samples, hidden, clip = 100, 50, 128, 5.0
    gen_lr = 1e-3
    gen_depth = 3
    # set on one tuning fold per dataset: short + regularised for n=140, long for n=18,500
    steps_small, steps_large, drop, wd = 500, 20000, 0.1, 1e-2

    def _denoiser(self, p):
        import torch, torch.nn as nn
        H, dr, L = self.hidden, self.drop if not self._large else 0.0, self.gen_depth
        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.enc = nn.Sequential(nn.Linear(p, 64), nn.ReLU())
                layers = [nn.Linear(64 + 1 + 16, H), nn.SiLU()]  # gen_depth hidden layers (default 3, as before)
                for k in range(1, L):
                    layers += [nn.Dropout(dr), nn.Linear(H, H), nn.SiLU()]
                s.body = nn.Sequential(*layers, nn.Linear(H, 1))
            def forward(s, x, y, t):
                f = torch.arange(8, dtype=torch.float32)
                ang = t[:, None].float() / 100 * torch.exp(f * 0.8)
                emb = torch.cat([torch.sin(ang), torch.cos(ang)], 1)
                return s.body(torch.cat([s.enc(x), y[:, None], emb], 1)).squeeze(-1)
        return Net()

    def fit(self, d):
        import torch
        torch.set_num_threads(1); torch.manual_seed(0)
        self.prep(d)
        X = self.features(d)
        self.mu, sd = X.mean(0), X.std(0)
        self.sd = np.where(sd < 1e-3, 1.0, sd)
        nb = self.n_basis
        self.mu[:nb], self.sd[:nb] = 0.0, 1.0
        z = d["lz"].to_numpy(); self.zm, self.zs = z.mean(), z.std()
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor((z - self.zm) / self.zs, dtype=torch.float32)
        s = np.linspace(0, 1, self.T + 1)  # cosine noise schedule
        ab = np.cos((s + 0.008) / 1.008 * np.pi / 2) ** 2
        self.betas = torch.tensor(np.clip(1 - ab[1:] / ab[:-1], 1e-5, 0.999), dtype=torch.float32)
        self.abar = torch.cumprod(1 - self.betas, 0)
        self._large = len(z) > LARGE
        self.net = self._denoiser(X.shape[1])
        large = len(z) > LARGE
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.gen_lr, weight_decay=1e-4 if large else self.wd)
        steps, batch = (self.steps_large, 512) if large else (self.steps_small, len(z))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for it in range(steps):
            b = torch.randint(0, len(z), (batch,)) if large else torch.arange(len(z))
            t = torch.randint(0, self.T, (len(b),))
            eps = torch.randn(len(b))
            a = self.abar[t]
            y_t = a.sqrt() * yt[b] + (1 - a).sqrt() * eps
            loss = ((self.net(Xt[b], y_t, t) - eps) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        self.net.eval()
        return self

    def predict(self, d):
        import torch
        torch.manual_seed(1)
        X = torch.tensor((self.features(d) - self.mu) / self.sd, dtype=torch.float32)
        out_m, out_v, out_q = [], [], []
        with torch.no_grad():
            for chunk in X.split(1000):
                Xr = chunk.repeat_interleave(self.samples, 0)
                y = torch.randn(len(Xr))
                for t in reversed(range(self.T)):
                    tt = torch.full((len(Xr),), t)
                    a, ab, b = 1 - self.betas[t], self.abar[t], self.betas[t]
                    eps = self.net(Xr, y, tt)
                    # posterior-mean step through the predicted clean value, clipped to +-5 training SDs
                    # ("clip denoised", Ho et al. 2020): algebraically the textbook update when no clipping
                    # binds, but stops 1/sqrt(1 - beta_t) from amplifying denoiser errors at the noisiest steps
                    x0 = ((y - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-self.clip, self.clip)
                    ab_prev = self.abar[t - 1] if t > 0 else torch.tensor(1.0)
                    y = (ab_prev.sqrt() * b / (1 - ab)) * x0 + (a.sqrt() * (1 - ab_prev) / (1 - ab)) * y
                    if t > 0:
                        y = y + b.sqrt() * torch.randn(len(Xr))  # sigma_t^2 = beta_t, as before
                Y = y.view(len(chunk), self.samples).numpy()
                out_m.append(Y.mean(1)); out_v.append(Y.var(1)); out_q.append(np.quantile(Y, QLEVELS, axis=1).T)
        m, v, q = np.concatenate(out_m), np.concatenate(out_v), np.concatenate(out_q)
        return m * self.zs + self.zm, np.maximum(v, 1e-9) * self.zs ** 2, q * self.zs + self.zm


ALL_MODELS += [Diffusion]


# ---------------------------------------------------------------- foundation model
_GEOCLIP = {}


def geoclip_embeddings():
    """GeoCLIP location-encoder embeddings (Vivanco Cepeda et al., NeurIPS 2023;
    weights ship with the `geoclip` PyPI package) for every location of the
    current dataset, keyed by (x, y). Cached on disk; no labels used. MODIS and its simulated version only."""
    if DATASET not in _GEOCLIP:
        f = f"{HERE}/data/geoclip_{DATASET}.npz"
        if not os.path.exists(f):
            import torch
            from geoclip import LocationEncoder
            d, g = load(DATASET)
            locs = pd.concat([d[["x", "y"]], g[["x", "y"]]]) if g is not None else d[["x", "y"]]
            locs = locs.drop_duplicates().reset_index(drop=True)
            if DATASET not in ("heaton", "heatonsim"):
                raise ValueError("geographic embeddings need real longitudes and latitudes (MODIS only)")
            lon = locs.x.to_numpy() / (np.cos(np.radians(35.7)) * 111.32) - 93.6
            lat = locs.y.to_numpy() / 110.57 + 35.7
            enc = LocationEncoder().eval()
            with torch.no_grad():
                E = torch.cat([enc(c) for c in torch.tensor(np.c_[lat, lon], dtype=torch.float32).split(4096)]).numpy()
            np.savez(f, xy=locs.to_numpy(), E=E)
        z = np.load(f)
        _GEOCLIP[DATASET] = ({(a, b): i for i, (a, b) in enumerate(z["xy"])}, z["E"])
    return _GEOCLIP[DATASET]


class GeoCLIPMLP(_TorchMLP):
    """Base class of the location-encoder predictors: pretrained GeoCLIP location embedding (512-d -> 32 PCA components
    fitted on the training fold), optionally with covariates, fed to the same MLP ensemble as the coordinate NN. Not an
    entrant itself (MODIS has no covariates); GeoCLIPOnly and SatCLIPMLP are."""
    name, family = "GeoCLIP embedding + covariates (MLP)", "Foundation model"
    use_cov = True
    n_pca = 32

    def _emb(self, d):
        idx, E = geoclip_embeddings()
        return E[[idx[(a, b)] for a, b in xy(d)]]

    def prep(self, d):
        from sklearn.decomposition import PCA
        self.pca = PCA(self.n_pca, random_state=0).fit(self._emb(d))

    def features(self, d):
        Z = self.pca.transform(self._emb(d))
        return np.column_stack([Z, covariates(d)]) if self.use_cov else Z


class GeoCLIPOnly(GeoCLIPMLP):
    name = "GeoCLIP embedding only (MLP)"
    use_cov = False


ALL_MODELS += [GeoCLIPOnly]


# ---------------------------------------------------------------- flow matching
class FlowMatching(Diffusion):
    """Conditional flow matching / rectified flow (Lipman et al. 2023; Liu et al. 2023).
    Same conditioning features, network and training budget as the diffusion model,
    but the network learns the velocity v = y - z of the straight path
    y_t = (1 - t) z + t y from noise z ~ N(0, 1) to the data, and sampling
    integrates dy/dt = v(y, t, x) with `ode_steps` Euler steps."""
    name, family = "Flow matching (conditional)", "Neural network"
    ode_steps = 20

    def fit(self, d):
        import torch
        torch.set_num_threads(1); torch.manual_seed(0)
        self.prep(d)
        X = self.features(d)
        self.mu, sd = X.mean(0), X.std(0)
        self.sd = np.where(sd < 1e-3, 1.0, sd)
        nb = self.n_basis
        self.mu[:nb], self.sd[:nb] = 0.0, 1.0
        z = d["lz"].to_numpy(); self.zm, self.zs = z.mean(), z.std()
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor((z - self.zm) / self.zs, dtype=torch.float32)
        self._large = large = len(z) > LARGE
        self.net = self._denoiser(X.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.gen_lr, weight_decay=1e-4 if large else self.wd)
        steps, batch = (self.steps_large, 512) if large else (self.steps_small, len(z))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for it in range(steps):
            b = torch.randint(0, len(z), (batch,)) if large else torch.arange(len(z))
            t = torch.rand(len(b))
            z0 = torch.randn(len(b))
            y_t = (1 - t) * z0 + t * yt[b]
            loss = ((self.net(Xt[b], y_t, t * 100) - (yt[b] - z0)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        self.net.eval()
        return self

    def predict(self, d):
        import torch
        torch.manual_seed(1)
        X = torch.tensor((self.features(d) - self.mu) / self.sd, dtype=torch.float32)
        out_m, out_v, out_q = [], [], []
        h = 1.0 / self.ode_steps
        with torch.no_grad():
            for chunk in X.split(1000):
                Xr = chunk.repeat_interleave(self.samples, 0)
                y = torch.randn(len(Xr))
                for k in range(self.ode_steps):
                    y = y + h * self.net(Xr, y, torch.full((len(Xr),), k * h * 100))
                Y = y.view(len(chunk), self.samples).numpy()
                out_m.append(Y.mean(1)); out_v.append(Y.var(1)); out_q.append(np.quantile(Y, QLEVELS, axis=1).T)
        m, v, q = np.concatenate(out_m), np.concatenate(out_v), np.concatenate(out_q)
        return m * self.zs + self.zm, np.maximum(v, 1e-9) * self.zs ** 2, q * self.zs + self.zm


ALL_MODELS += [FlowMatching]


# ---------------------------------------------------------------- tabular & SatCLIP foundation models
def _torch_threads():
    import torch
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 1)))


def _tab_X(d):
    return np.column_stack([xy(d), covariates(d)])


def _local_groups(xy_tr, xy_te, context, group=4000, seed=0):
    """Local context for in-context learners on large data: the test points are split into spatially compact groups
    (k-means, about `group` points each), and each group is predicted from the `context` training points closest to
    any of its points. Yields (training indices, test indices)."""
    from sklearn.cluster import KMeans
    ng = max(1, int(np.ceil(len(xy_te) / group)))
    lab = KMeans(ng, n_init=3, random_state=seed).fit_predict(xy_te) if ng > 1 else np.zeros(len(xy_te), int)
    for g in range(ng):
        te = np.where(lab == g)[0]
        dist, _ = cKDTree(xy_te[te]).query(xy_tr, k=1)
        yield np.argsort(dist, kind="stable")[:context], te


def _tab_fit_predict(make_model, predict_fn, d_tr, d_te, context, ctx_mode):
    """Fit-and-predict for in-context learners: global (all rows, or a random `context` rows) or local context."""
    Xtr, ytr, Xte = _tab_X(d_tr), d_tr["lz"].to_numpy(), _tab_X(d_te)
    if len(ytr) <= context or ctx_mode == "random":
        i = np.random.default_rng(0).choice(len(ytr), context, replace=False) if len(ytr) > context else slice(None)
        m = make_model(); m.fit(Xtr[i], ytr[i]); return predict_fn(m, Xte)
    mu, var, Q = np.empty(len(Xte)), np.empty(len(Xte)), np.empty((len(Xte), len(QLEVELS)))
    for tr, te in _local_groups(xy(d_tr), xy(d_te), context):
        m = make_model(); m.fit(Xtr[tr], ytr[tr]); mu[te], var[te], Q[te] = predict_fn(m, Xte[te])
    return mu, var, Q


class TabPFN:
    """TabPFN v2 regressor (Hollmann et al., Nature 2025; Prior Labs License 1.1,
    Built with TabPFN): in-context prediction from the training rows, no gradient
    training. Inputs = coordinates + covariates. On large data the context is local: each spatially compact group of
    test points is predicted from the `context` nearest training rows (ctx_mode="random": a random subsample).
    Native uncertainty = its predictive quantiles."""
    name, family = "TabPFN v2 (tabular foundation model)", "Foundation model"
    context, n_estimators, version = 10000, 8, None
    ctx_mode = os.environ.get("CTX_MODE", "local")  # "random": the alternative chosen against "local" by inner CV

    def _make(self):
        from tabpfn import TabPFNRegressor
        dev = "cuda" if os.environ.get("TABPFN_DEVICE") == "cuda" else "cpu"
        if self.version is None:
            return TabPFNRegressor(model_path=f"{HERE}/data/weights/tabpfn-v2-regressor.ckpt", device=dev,
                                   n_estimators=self.n_estimators, ignore_pretraining_limits=True, random_state=0)
        from tabpfn.constants import ModelVersion
        return TabPFNRegressor.create_default_for_version(ModelVersion(self.version), device=dev, n_estimators=self.n_estimators,
                                                         ignore_pretraining_limits=True, random_state=0)

    @staticmethod
    def _pred(m, X):
        out = m.predict(X, output_type="full", quantiles=list(QLEVELS))
        Q = np.column_stack(out["quantiles"])
        var = ((Q[:, -1] - Q[:, 0]) / 3.29) ** 2  # Gaussian-equivalent variance from the 90% range
        return out["mean"], np.maximum(var, 1e-9), Q

    def fit(self, d):
        _torch_threads(); self.d = d; return self

    def predict(self, d):
        return _tab_fit_predict(self._make, self._pred, self.d, d, self.context, self.ctx_mode)


class TabPFN35(TabPFN):
    """TabPFN-3.5 (Prior Labs, 2026), the current TabPFN release, with a larger local context. Needs TABPFN_TOKEN
    (licence accepted at ux.priorlabs.ai) to download the weights."""
    name = "TabPFN-3.5 (tabular foundation model)"
    context, n_estimators, version = 50000, 8, "v3.5"


class TabICL:
    """TabICL v2 regressor (Qu et al., ICML 2025 / 2026; BSD-3): in-context learning. Inputs = coordinates +
    covariates. On large data the context is local, as for TabPFN. Native uncertainty = its predictive quantiles."""
    name, family = "TabICL v2 (tabular foundation model)", "Foundation model"
    context, n_estimators = 20000, None  # None = TabICL's default ensemble size
    ctx_mode = os.environ.get("CTX_MODE", "local")  # "random": the alternative chosen against "local" by inner CV

    def _make(self):
        from tabicl import TabICLRegressor
        kw = {} if self.n_estimators is None else {"n_estimators": self.n_estimators}
        return TabICLRegressor(device="cpu", random_state=0, **kw)

    @staticmethod
    def _pred(m, X):
        out = m.predict(X, output_type=["mean", "quantiles"], alphas=list(QLEVELS))
        Q = np.asarray(out["quantiles"])
        if Q.shape[0] != len(X):
            Q = Q.T
        Q = np.sort(Q, axis=1)
        var = ((Q[:, -1] - Q[:, 0]) / 3.29) ** 2
        return np.asarray(out["mean"]), np.maximum(var, 1e-9), Q

    def fit(self, d):
        _torch_threads(); self.d = d; return self

    def predict(self, d):
        return _tab_fit_predict(self._make, self._pred, self.d, d, self.context, self.ctx_mode)


_SATCLIP = {}


def satclip_embeddings():
    """SatCLIP location-encoder embeddings (Klemmer et al. 2025; MIT; ResNet50,
    L = 40 spherical harmonics) for every location, keyed by (x, y). Cached on disk."""
    if DATASET not in _SATCLIP:
        f = f"{HERE}/data/satclip_{DATASET}.npz"
        if not os.path.exists(f):
            import sys, torch
            sys.path.insert(0, f"{HERE}/third_party")
            from satclip.load_lightweight import get_satclip_loc_encoder
            idx, _ = geoclip_embeddings()  # same location set and lon/lat conversion
            locs = np.array(list(idx.keys()))
            lon = locs[:, 0] / (np.cos(np.radians(35.7)) * 111.32) - 93.6
            lat = locs[:, 1] / 110.57 + 35.7
            enc = get_satclip_loc_encoder(f"{HERE}/data/weights/satclip-resnet50-l40.ckpt", "cpu")
            with torch.no_grad():
                E = torch.cat([enc(c) for c in torch.tensor(np.c_[lon, lat], dtype=torch.float64).split(4096)]).float().numpy()
            np.savez(f, xy=locs, E=E)
        z = np.load(f)
        _SATCLIP[DATASET] = ({(a, b): i for i, (a, b) in enumerate(z["xy"])}, z["E"])
    return _SATCLIP[DATASET]


class SatCLIPMLP(GeoCLIPMLP):
    """Pretrained SatCLIP location embedding (satellite-image contrastive; coarse,
    ~continental-to-regional scale) -> 32 PCA components + covariates -> MLP ensemble."""
    name = "SatCLIP embedding + covariates (MLP)"

    def _emb(self, d):
        idx, E = satclip_embeddings()
        return E[[idx[(a, b)] for a, b in xy(d)]]


ALL_MODELS += [TabPFN, TabICL, SatCLIPMLP, TabPFN35]


# Models that do not apply to a dataset, by exact class name (not inherited). GeoCLIP and SatCLIP need real longitudes and
# latitudes (MODIS only); without covariates, the "+ covariates" coordinate NN and DeepKriging duplicate their
# coordinate-only versions exactly.
_GEO = {"GeoCLIPOnly", "SatCLIPMLP"}
EXCLUDE = {"sic97": set(_GEO)}
EXCLUDE["heaton"] = {"CoordCovMLP", "DeepKriging"}  # no covariates: '+ cov.' variants duplicate their x, y versions
# (GCN and GCNLabel: > 1 h per fit on the 148k-node graph on CPU; run on GPUs, as on KAUST)
EXCLUDE["heatonsim"] = set(EXCLUDE["heaton"])  # same grid, entrants and exclusions as MODIS
for _ds in ("sic2004", "sic2004e") + KAUST + K21 + KAUST_B:
    EXCLUDE[_ds] = _GEO | {"CoordCovMLP", "DeepKriging"}


def applies(cls, ds):
    return cls.__name__ not in EXCLUDE.get(ds, set())


# ---------------------------------------------------------------- paradigms added during development
def _n_threads():
    return int(os.environ.get("TORCH_THREADS", 1))


class GradientBoosting:
    """Gradient-boosted trees (LightGBM) on coordinates, rotated coordinates and covariates. Rotated copies of the
    coordinates let axis-aligned splits follow oblique structure. Predictive distribution: one quantile model per level."""
    name, family = "Gradient boosting (LightGBM)", "Machine learning"
    n_estimators, learning_rate, num_leaves, min_child, feat_frac, rot = 500, 0.05, 31, 20, 1.0, 4

    def _X(self, d):
        c = (xy(d) - self.c0) / self.cs
        cols = [c] + [c @ np.array([np.cos(a), np.sin(a)])[:, None] for a in np.linspace(0, np.pi, self.rot, endpoint=False)[1:]]
        return np.column_stack(cols + [covariates(d)])

    def _model(self, n, **kw):
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=self.n_estimators, learning_rate=self.learning_rate, num_leaves=self.num_leaves,
                                 min_child_samples=max(2, min(self.min_child, n // 10)), colsample_bytree=self.feat_frac,
                                 subsample=0.8, subsample_freq=1, n_jobs=_n_threads(), random_state=0, verbose=-1, **kw)

    def fit(self, d):
        c = xy(d); self.c0, self.cs = c.mean(0), c.std(0).mean()
        X, y = self._X(d), d["lz"].to_numpy(float)
        self.m = self._model(len(y)).fit(X, y)
        self.q = [self._model(len(y), objective="quantile", alpha=float(a)).fit(X, y) for a in QLEVELS]
        return self

    def predict(self, d):
        X = self._X(d)
        Q = np.sort(np.column_stack([q.predict(X) for q in self.q]), axis=1)
        var = ((Q[:, -2] - Q[:, 1]) / (2 * 1.2816)) ** 2  # from the 10% and 90% quantiles
        return self.m.predict(X), np.maximum(var, 1e-9), Q


def _cov_from_vgm(h, vgm):
    """Covariance implied by a bounded variogram with nugget: C(0) = sill, C(h) = sill - gamma(h)."""
    sill = vgm[0] + vgm[1]
    return np.where(h > 0, sill - sph(h, *vgm), sill)


def _vecchia(coords, vgm, m, seed=0):
    """Nearest-neighbour (Vecchia) factors of a covariance: for a random ordering, each point is regressed on its m
    nearest predecessors. Returns order, neighbour indices (-1 = none), weights b and conditional variances F."""
    n = len(coords); order = np.random.default_rng(seed).permutation(n); rank = np.empty(n, int); rank[order] = np.arange(n)
    kq = min(n, 4 * m + 1)
    _, cand = cKDTree(coords).query(coords, k=kq)
    NB = np.full((n, m), -1); B = np.zeros((n, m)); F = np.empty(n)
    for i in range(n):
        prev = [j for j in cand[i] if rank[j] < rank[i]][:m]
        if not prev:
            F[i] = _cov_from_vgm(np.array(0.0), vgm); continue
        P = coords[prev]
        Cnn = _cov_from_vgm(np.linalg.norm(P[:, None] - P[None], axis=-1), vgm) + 1e-8 * np.eye(len(prev))
        cni = _cov_from_vgm(np.linalg.norm(P - coords[i], axis=-1), vgm)
        b = np.linalg.solve(Cnn, cni)
        NB[i, :len(prev)], B[i, :len(prev)] = prev, b
        F[i] = max(_cov_from_vgm(np.array(0.0), vgm) - cni @ b, 1e-8)
    return NB, B, F


class NNGLS:
    """Neural network with Gaussian-process errors, following NN-GLS (Zhan and Datta, 2024): the mean is a network of the
    covariates (of the coordinates, as a smooth low-capacity trend, when a dataset has no covariates), and the spatial
    dependence is carried by an exponential covariance. The network is trained with a generalised-least-squares loss in
    which residuals are decorrelated by a nearest-neighbour (Vecchia) approximation of the covariance, starting from the
    covariance of the linear-trend residuals and re-estimating it from the network residuals between rounds.
    Prediction: network mean + kriging of the residuals. Native uncertainty: the kriging variance."""
    name, family = "NN-GLS (network mean, NNGP errors)", "Neural network"
    hidden, dropout, lr, wd, m_nn, rounds, epochs, patience, batch = (32, 16), 0.0, 3e-3, 1e-2, 15, 2, 1500, 40, 512

    def _raw(self, d):
        cov = covariates(d)
        return cov if cov.shape[1] else xy(d)

    def _feat(self, d):
        return (self._raw(d) - self.mu) / self.sd

    def _train(self, net, X, y, NB=None, B=None, F=None):
        import torch
        rng = np.random.default_rng(0); n = len(y)
        idx = rng.permutation(n); nv = max(10, int(0.1 * n)); va, tr = idx[:nv], idx[nv:]
        Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
        gls = NB is not None
        if gls:
            NBt, Bt, Ft = torch.tensor(np.maximum(NB, 0)), torch.tensor(B, dtype=torch.float32), torch.tensor(F, dtype=torch.float32)
            mask = torch.tensor(NB >= 0, dtype=torch.float32)

        def loss_on(rows):
            r_all = yt - net(Xt).squeeze(-1) if (len(y) <= LARGE or not gls) else None
            if not gls:
                return ((net(Xt[rows]).squeeze(-1) - yt[rows]) ** 2).mean()
            if r_all is None:  # large n: evaluate the network on the rows and their neighbours only
                u, inv = torch.unique(torch.cat([rows, NBt[rows].reshape(-1)]), return_inverse=True)
                r_u = yt[u] - net(Xt[u]).squeeze(-1)
                ri, rn = r_u[inv[:len(rows)]], r_u[inv[len(rows):]].reshape(len(rows), -1)
            else:
                ri, rn = r_all[rows], r_all[NBt[rows]]
            e = (ri - (Bt[rows] * mask[rows] * rn).sum(1)) / torch.sqrt(Ft[rows])
            return (e ** 2).mean()

        trt, vat = torch.tensor(tr), torch.tensor(va)
        best, state, wait = np.inf, None, 0
        large = n > LARGE
        for ep in range(self.epochs if not large else 60):
            net.train()
            for b in (trt[torch.randperm(len(trt))].split(self.batch) if large else [trt]):
                opt.zero_grad(); l = loss_on(b); l.backward(); opt.step()
            if not large and ep % 5:
                continue
            net.eval()
            with torch.no_grad():
                vl = loss_on(vat).item()
            if vl < best - 1e-5:
                best, wait, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait > (self.patience if not large else 6):
                    break
        net.load_state_dict(state); net.eval()
        return net

    def fit(self, d):
        import torch
        torch.set_num_threads(_n_threads()); torch.manual_seed(0)
        Xr = self._raw(d); self.mu, sd = Xr.mean(0), Xr.std(0); self.sd = np.where(sd < 1e-9, 1, sd)
        X, z = self._feat(d), d["lz"].to_numpy(float)
        self.zm, self.zs = z.mean(), z.std(); y = (z - self.zm) / self.zs
        self.c = xy(d)
        r = y - (LinearTrend().fit(d).predict(d)[0] - self.zm) / self.zs  # round 0: covariance of the linear-trend residuals
        net = _TorchMLP._net(self, X.shape[1])
        for _ in range(self.rounds):
            self.vgm, _ = fit_variogram(self.c, r, model="exp")
            NB, B, F = _vecchia(self.c, self.vgm, min(self.m_nn, len(y) - 1))
            net = self._train(net, X, y, NB, B, F)
            with torch.no_grad():
                r = y - net(torch.tensor(X, dtype=torch.float32)).squeeze(-1).numpy()
        self.r = r
        self.vgm, _ = fit_variogram(self.c, self.r, model="exp")
        self.net = net
        return self

    def predict(self, d):
        import torch
        with torch.no_grad():
            f = self.net(torch.tensor(self._feat(d), dtype=torch.float32)).squeeze(-1).numpy()
        m, v = kriging(self.c, self.r, np.ones((len(self.r), 1)), xy(d), np.ones((len(d), 1)), self.vgm)
        return (f + m) * self.zs + self.zm, v * self.zs ** 2


class NeuralProcess:
    """Attentive neural process with a local context set, in the spirit of attentive and transformer neural processes
    (Kim et al., 2019; Nguyen and Grover, 2022): for each target, the k nearest observations form the context; a
    transformer encodes one token per context point (offset, distance, value, covariates) together with a target query
    token, and outputs a Gaussian predictive mean and variance. Meta-trained on the training data by predicting each
    training point from its k nearest other training points (Gaussian negative log-likelihood); ensemble of members."""
    name, family = "Neural process (local attentive)", "Neural network"
    k, d_model, heads, n_layers, lr, steps, batch, members, patience = 32, 64, 4, 2, 1e-3, 4000, 256, 3, 8

    def _net(self, p_tok, p_q):
        import torch.nn as nn

        class NP(nn.Module):
            def __init__(s):
                super().__init__()
                s.tok = nn.Sequential(nn.Linear(p_tok, self.d_model), nn.ReLU(), nn.Linear(self.d_model, self.d_model))
                s.qry = nn.Sequential(nn.Linear(p_q, self.d_model), nn.ReLU(), nn.Linear(self.d_model, self.d_model))
                layer = nn.TransformerEncoderLayer(self.d_model, self.heads, 2 * self.d_model, dropout=0.0, batch_first=True)
                s.enc = nn.TransformerEncoder(layer, self.n_layers)
                s.out = nn.Linear(self.d_model, 2)

            def forward(s, T, Q):
                h = s.enc(__import__("torch").cat([s.qry(Q)[:, None], s.tok(T)], 1))[:, 0]
                o = s.out(h)
                return o[:, 0], o[:, 1].clamp(-8, 6)
        return NP()

    def _tokens(self, c_t, cov_t, idx):
        """Context tokens for targets at c_t (covariates cov_t) with context indices idx (n, k)."""
        off = (self.c[idx] - c_t[:, None]) / self.L
        dist = np.linalg.norm(off, axis=-1, keepdims=True)
        T = [off, dist, self.y[idx][..., None]]
        if self.cov.shape[1]:
            T.append(self.cov[idx] - cov_t[:, None])
        Q = np.column_stack([np.ones(len(c_t))] + ([cov_t] if self.cov.shape[1] else []))
        return np.concatenate(T, -1).astype(np.float32), Q.astype(np.float32)

    def fit(self, d):
        import torch
        torch.set_num_threads(_n_threads())
        self.c = xy(d); cov = covariates(d); self.cm, cs = cov.mean(0) if cov.shape[1] else 0, cov.std(0) if cov.shape[1] else 1
        self.cs = np.where(np.asarray(cs) < 1e-9, 1, cs); self.cov = (cov - self.cm) / self.cs if cov.shape[1] else cov
        z = d["lz"].to_numpy(float); self.zm, self.zs = z.mean(), z.std(); self.y = (z - self.zm) / self.zs
        n = len(z); self.kk = min(self.k, n - 2); self.tree = cKDTree(self.c)
        _, nb = self.tree.query(self.c, k=self.kk + 1); nb = nb[:, 1:]          # exclude the point itself
        self.L = np.median(np.linalg.norm(self.c[nb[:, -1]] - self.c, axis=-1)) + 1e-9
        T, Q = self._tokens(self.c, self.cov, nb)
        Tt, Qt, yt = torch.tensor(T), torch.tensor(Q), torch.tensor(self.y, dtype=torch.float32)
        self.nets, self.noise = [], []
        rng = np.random.default_rng(0)
        for mbr in range(self.members):
            torch.manual_seed(mbr)
            idx = rng.permutation(n); nv = max(10, int(0.1 * n)); va, tr = torch.tensor(idx[:nv]), torch.tensor(idx[nv:])
            net = self._net(T.shape[-1], Q.shape[-1]); opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
            best, state, wait = np.inf, None, 0
            for step in range(self.steps):
                b = tr[torch.randint(len(tr), (min(self.batch, len(tr)),))]
                net.train(); opt.zero_grad()
                mu, lv = net(Tt[b], Qt[b]); loss = (0.5 * lv + 0.5 * (yt[b] - mu) ** 2 / lv.exp()).mean()
                loss.backward(); opt.step()
                if step % 100:
                    continue
                net.eval()
                with torch.no_grad():
                    mu, lv = net(Tt[va], Qt[va]); vl = (0.5 * lv + 0.5 * (yt[va] - mu) ** 2 / lv.exp()).mean().item()
                if vl < best - 1e-4:
                    best, wait, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    wait += 1
                    if wait > self.patience:
                        break
            net.load_state_dict(state); net.eval(); self.nets.append(net)
        return self

    def predict(self, d):
        import torch
        c0 = xy(d); cov0 = (covariates(d) - self.cm) / self.cs if self.cov.shape[1] else np.zeros((len(d), 0))
        _, nb = self.tree.query(c0, k=self.kk)
        M, V = [], []
        for a in range(0, len(d), 4096):
            T, Q = self._tokens(c0[a:a + 4096], cov0[a:a + 4096], nb[a:a + 4096])
            with torch.no_grad():
                outs = [n(torch.tensor(T), torch.tensor(Q)) for n in self.nets]
            M.append(np.stack([o[0].numpy() for o in outs])); V.append(np.stack([o[1].exp().numpy() for o in outs]))
        Mu, Va = np.concatenate(M, 1), np.concatenate(V, 1)
        mean = Mu.mean(0); var = Va.mean(0) + Mu.var(0)
        return mean * self.zs + self.zm, var * self.zs ** 2


ALL_MODELS += [GradientBoosting, NNGLS, NeuralProcess]

# deepspat failed to fit on these datasets (REML drives the nugget to zero; the float32 neighbour covariance becomes
# singular at every learning rate tried; see results2/<ds>/deepspat_failed.txt or deepspat_fallback.txt): reported as failed
for _ds in ("sic2004e", "kaust1a1", "kaust1a2", "kaust3a1z2", "kaust21ng1", "kaust21ng2",
            "kaust21g01", "kaust21g02", "kaust21g04", "kaust21g05", "kaust21g07"):
    EXCLUDE.setdefault(_ds, set()).add("DeepSpat")
if os.environ.get("DEEPSPAT") == "0":  # deepspat needs R with the deepspat package; DEEPSPAT=0 leaves it out
    for _ds in list(EXCLUDE) + list(KAUST) + list(K21) + list(KAUST_B) + ["sic97", "sic2004", "sic2004e", "heaton", "heatonsim"]:
        EXCLUDE.setdefault(_ds, set()).add("DeepSpat")
if os.environ.get("TABPFN35") == "0":  # TabPFN-3.5 needs a licence token to download its weights; TABPFN35=0 leaves it out
    for _ds in list(EXCLUDE) + list(KAUST) + list(K21) + list(KAUST_B) + ["sic97", "sic2004", "sic2004e", "heaton", "heatonsim"]:
        EXCLUDE.setdefault(_ds, set()).add("TabPFN35")


class VecchiaGP:
    """Gaussian process with Vecchia-approximated likelihood (Vecchia, 1988; Katzfuss and Guinness, 2021), in the spirit
    of GpGp (Guinness, 2018): anisotropic Matern covariance (smoothness nu fixed per configuration) with nugget, fitted
    by maximum Vecchia likelihood on ALL training points (coarse-to-fine grid ordering, m nearest previous neighbours),
    after removing a linear trend in the coordinates and covariates by least squares. Prediction: kriging of the
    residuals from the m_pred nearest training points under the fitted covariance."""
    name, family = "Vecchia GP (Matern, full-data likelihood)", "Geostatistics"
    nu, m, m_pred, trend, iters = 1.5, 30, 60, True, 60

    def _F(self, d):
        return np.column_stack([np.ones(len(d)), xy(d), covariates(d)]) if self.trend else np.ones((len(d), 1))

    @staticmethod
    def _order(c, seed=0):
        """Coarse-to-fine ordering (an approximation of max-min ordering): one point per cell of successively finer grids."""
        n = len(c); rng = np.random.default_rng(seed); perm = rng.permutation(n)
        lo, span = c.min(0), np.ptp(c, 0).max() + 1e-12
        taken = np.zeros(n, bool); order = []
        L = 0
        while taken.sum() < n and L < 30:
            g = 2 ** L
            cell = np.floor((c[perm] - lo) / span * g).clip(0, g - 1).astype(np.int64)
            key = cell[:, 0] * g + cell[:, 1]
            cand = perm[~taken[perm]]; kc = key[~taken[perm]]
            _, first = np.unique(kc, return_index=True)
            new = cand[np.sort(first)]
            order.extend(new.tolist()); taken[new] = True; L += 1
        order.extend(np.where(~taken)[0].tolist())
        return np.array(order)

    def _cov(self, torch, A, B, th):
        """Matern covariance between point sets A (..., p, 2) and B (..., q, 2); th = (log sill, log ls1, log ls2, log nugget)."""
        ls = torch.exp(th[1:3])
        h = torch.cdist(A / ls, B / ls).clamp_min(0)
        s2 = torch.exp(th[0])
        if self.nu == 0.5:
            return s2 * torch.exp(-h)
        if self.nu == 1.5:
            r = np.sqrt(3) * h; return s2 * (1 + r) * torch.exp(-r)
        r = np.sqrt(5) * h; return s2 * (1 + r + r ** 2 / 3) * torch.exp(-r)

    def fit(self, d):
        import torch
        torch.set_num_threads(_n_threads())
        c = xy(d); self.c0, self.cs = c.mean(0), c.std(0).mean() + 1e-12
        c = (c - self.c0) / self.cs
        z = d["lz"].to_numpy(float); F = self._F(d)
        self.beta, *_ = np.linalg.lstsq(F, z, rcond=None)
        r = z - F @ self.beta; self.rs = r.std() + 1e-12; r = r / self.rs
        o = self._order(c); co, ro = c[o], r[o]; n = len(r); m = min(self.m, n - 1)
        kq = min(n, 6 * m + 1)
        _, cand = cKDTree(co).query(co, k=kq)
        cand = np.where(cand < np.arange(n)[:, None], cand, n)  # keep previous points only (ordering = row index)
        cand = np.take_along_axis(cand, np.argsort(cand >= n, axis=1, kind="stable"), axis=1)  # previous points, nearest first
        NB = cand[:, :m]
        mask = NB < n; NB = np.where(mask, NB, 0)
        C = torch.tensor(co, dtype=torch.float64); R = torch.tensor(ro, dtype=torch.float64)
        NBt, Mt = torch.tensor(NB), torch.tensor(mask, dtype=torch.float64)
        th = torch.tensor([0.0, np.log(0.2), np.log(0.2), np.log(0.1)], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([th], lr=0.5, max_iter=self.iters, line_search_fn="strong_wolfe")
        chunk = 20000

        def nll():
            opt.zero_grad(); tot = 0.0
            for a in range(0, n, chunk):
                idx = torch.arange(a, min(n, a + chunk))
                Pn, Mn = C[NBt[idx]], Mt[idx]                      # (b, m, 2), (b, m)
                Knn = self._cov(torch, Pn, Pn, th) * (Mn[:, :, None] * Mn[:, None, :])
                eye = torch.eye(m, dtype=torch.float64)
                Knn = Knn + eye * (torch.exp(th[3]) + 1e-8) * Mn[:, :, None] + eye * (1 - Mn)[:, :, None]
                kin = self._cov(torch, C[idx][:, None], Pn, th)[:, 0] * Mn
                L = torch.linalg.cholesky(Knn)
                b = torch.cholesky_solve(kin[:, :, None], L)[:, :, 0]
                cond = torch.exp(th[0]) + torch.exp(th[3]) - (b * kin).sum(1)
                mu = (b * R[NBt[idx]] * Mn).sum(1)
                l = 0.5 * (torch.log(cond.clamp_min(1e-10)) + (R[idx] - mu) ** 2 / cond.clamp_min(1e-10)).sum()
                l.backward(); tot += float(l)
            return torch.tensor(tot)
        opt.step(nll)
        self.th = th.detach(); self.C, self.R = C, torch.tensor(r, dtype=torch.float64)
        self.Ctr = c; self.tree = cKDTree(c / np.exp(self.th[1:3].numpy())); self.rres = r
        return self

    def predict(self, d):
        import torch
        c0 = (xy(d) - self.c0) / self.cs; ls = np.exp(self.th[1:3].numpy())
        k = min(self.m_pred, len(self.rres))
        _, nb = self.tree.query(c0 / ls, k=k); nb = nb.reshape(len(c0), -1)
        th = self.th; mu, var = np.empty(len(c0)), np.empty(len(c0))
        C = torch.tensor(self.Ctr, dtype=torch.float64); R = torch.tensor(self.rres, dtype=torch.float64)
        X0 = torch.tensor(c0, dtype=torch.float64)
        with torch.no_grad():
            for a in range(0, len(c0), 10000):
                idx = torch.arange(a, min(len(c0), a + 10000)); NBt = torch.tensor(nb[a:a + 10000])
                Pn = C[NBt]
                Knn = self._cov(torch, Pn, Pn, th) + torch.eye(k, dtype=torch.float64) * (torch.exp(th[3]) + 1e-8)
                kin = self._cov(torch, X0[idx][:, None], Pn, th)[:, 0]
                L = torch.linalg.cholesky(Knn)
                b = torch.cholesky_solve(kin[:, :, None], L)[:, :, 0]
                mu[a:a + len(idx)] = (b * R[NBt]).sum(1).numpy()
                var[a:a + len(idx)] = (torch.exp(th[0]) + torch.exp(th[3]) - (b * kin).sum(1)).clamp_min(1e-10).numpy()
        return self._F(d) @ self.beta + mu * self.rs, var * self.rs ** 2


ALL_MODELS += [VecchiaGP]


class DeepSpat:
    """Deep compositional spatial model (Zammit-Mangion et al., 2022; R package deepspat 0.3.5): the domain is warped by a
    composition of axial warping units, a radial basis block and a Mobius (LFT) layer, and the warped field is a
    nearest-neighbour Gaussian process with exponential covariance (deepspat_nn_GP, REML, m = 25 neighbours, learning rates
    x0.1 for stability at large n). A linear trend in the coordinates and covariates is removed by least squares first;
    coordinates are rescaled to [-0.5, 0.5]^2. Runs R through cluster/deepspat_fit.R (needs module R/4.5.2, R_LIBS_USER and
    RETICULATE_PYTHON set as in cluster/common.sh). Tuned like the other predictors over the warping architecture (arch: full, nolft, rbf2), the axial basis size r, the
    number of neighbors m and the optimization steps, at a learning-rate scale chosen by inner cross-validation. Native uncertainty: the
    predictive variance including measurement error (type = "response")."""
    name, family = "Deep compositional spatial model (deepspat)", "Geostatistics"
    m, nsteps, lr_scale, arch, r = 25, 150, 0.1, "full", 50

    def _F(self, d):
        return np.column_stack([np.ones(len(d)), xy(d), covariates(d)])

    def fit(self, d):
        c = xy(d); self.lo, self.span = c.min(0), np.ptp(c, 0).max() + 1e-12
        z = d["lz"].to_numpy(float); F = self._F(d)
        self.beta, *_ = np.linalg.lstsq(F, z, rcond=None)
        self.tr = pd.DataFrame({"s1": (c[:, 0] - self.lo[0]) / self.span - 0.5, "s2": (c[:, 1] - self.lo[1]) / self.span - 0.5,
                                "z": z - F @ self.beta})
        return self

    def predict(self, d):
        import subprocess, tempfile
        c = xy(d)
        te = pd.DataFrame({"s1": (c[:, 0] - self.lo[0]) / self.span - 0.5, "s2": (c[:, 1] - self.lo[1]) / self.span - 0.5})
        with tempfile.TemporaryDirectory() as tmp:
            ftr, fte, fout = (os.path.join(tmp, f) for f in ("train.csv", "test.csv", "pred.csv"))
            self.tr.to_csv(ftr, index=False); te.to_csv(fte, index=False)
            subprocess.run(["Rscript", os.path.join(HERE, "cluster", "deepspat_fit.R"), ftr, fte, fout, str(self.m),
                            str(self.nsteps), str(self.lr_scale), str(self.arch), str(self.r)], check=True)
            p = pd.read_csv(fout)
        mu = p["pred_mean"].to_numpy() + self._F(d) @ self.beta
        return mu, np.maximum(p["pred_var"].to_numpy(), 1e-12)


ALL_MODELS += [DeepSpat]


# ---------------------------------------------------------------- display names (tables and figures)
FAMILIES = ["Baselines", "Kriging & GPs", "Tree-based", "Neural networks", "Generative", "Graph NNs", "Foundation models"]
DISPLAY = {  # class name -> (short label, display family)
    "IDW": ("IDW", "Baselines"), "LinearTrend": ("Linear trend", "Baselines"),
    "OrdinaryKriging": ("Ordinary kriging", "Kriging & GPs"), "RegressionKriging": ("Regression kriging", "Kriging & GPs"),
    "UniversalKriging": ("KED", "Kriging & GPs"), "GaussianProcess": ("GP", "Kriging & GPs"),
    "RandomForest": ("Random forest", "Tree-based"), "RFsp": ("RFsp", "Tree-based"),
    "RFResidualKriging": ("RF + kriging", "Tree-based"),
    "CoordMLP": ("NN", "Neural networks"), "CoordCovMLP": ("NN-cov", "Neural networks"),
    "TrendCoordMLP": ("Trend + NN", "Neural networks"), "DeepKrigingCoordsOnly": ("DeepKriging", "Neural networks"),
    "DeepKriging": ("DeepKriging-cov", "Neural networks"), "TrendDeepKriging": ("Trend + DeepKriging", "Neural networks"),
    "DeepKrigingPaperCoordsOnly": ("DeepKriging-P", "Neural networks"),
    "DeepKrigingPaper": ("DeepKriging-P-cov", "Neural networks"),
    "TrendDeepKrigingPaper": ("Trend + DeepKriging-P", "Neural networks"),
    "Diffusion": ("Diffusion", "Generative"), "FlowMatching": ("Flow matching", "Generative"),
    "GCN": ("GCN", "Graph NNs"), "GCNLabel": ("GCN-L", "Graph NNs"),
    "TabPFN": ("TabPFN", "Foundation models"), "TabICL": ("TabICL", "Foundation models"),
    "GeoCLIPOnly": ("GeoCLIP", "Foundation models"),
    "SatCLIPMLP": ("SatCLIP", "Foundation models"),  # no covariates on MODIS, its only dataset
    "GradientBoosting": ("Gradient boosting", "Tree-based"), "NNGLS": ("NN-GLS", "Neural networks"),
    "NeuralProcess": ("Neural process", "Neural networks"),
    "TabPFN35": ("TabPFN-3.5", "Foundation models"), "VecchiaGP": ("Vecchia GP", "Kriging & GPs"),
    "DeepSpat": ("deepspat", "Kriging & GPs")}
assert set(DISPLAY) == {c.__name__ for c in ALL_MODELS}
SHORT_BY_NAME = {c.name: DISPLAY[c.__name__][0] for c in ALL_MODELS}
FAMILY_BY_NAME = {c.name: DISPLAY[c.__name__][1] for c in ALL_MODELS}

# paper-default DeepKriging follows the exclusions of our DeepKriging
for _ds, _ex in EXCLUDE.items():
    if "DeepKriging" in _ex:
        _ex.add("DeepKrigingPaper")

# Full-information versions: the exclusions of their base dataset, except the "+ covariates" network variants, which
# are run wherever a covariate exists (as on SIC97) and differ from their coordinate-only versions here
for _ds, _b in FULL.items():
    EXCLUDE[_ds] = set(EXCLUDE.get(_b, set())) - {"CoordCovMLP", "DeepKriging", "DeepKrigingPaper"}
# The paper reports these leaderboards with the full information only (merged by tools/merge_fullinfo.py): their base keys
# take the same entrant set. KAUST 3a joins when its full-information runs are merged.
MERGED = ("sic2004", "sic2004e", "kaust3a1z1", "kaust3a1z2", "kaust3a2z1", "kaust3a2z2")
for _ds, _b in FULL.items():
    if _b in MERGED:
        EXCLUDE[_b] = set(EXCLUDE[_ds])


def _wrap_full_information(cls):
    """fit: the fitting rows become the reference of the covariate; predict: restore the model's own reference."""
    f0, p0 = cls.__dict__.get("fit"), cls.__dict__.get("predict")
    if f0 is not None:
        def fit(self, d, *a, **k):
            if DATASET in FULL and "aux_raw" in d:
                _set_aux_ref(d); self._aux_d = d
            return f0(self, d, *a, **k)
        cls.fit = fit
    if p0 is not None:
        def predict(self, d, *a, **k):
            if DATASET in FULL and getattr(self, "_aux_d", None) is not None:
                _set_aux_ref(self._aux_d)
            return p0(self, d, *a, **k)
        cls.predict = predict


for _c in {k for c in ALL_MODELS for k in c.__mro__ if k is not object}:
    _wrap_full_information(_c)

# SIC97 without elevation: the exclusions of SIC97 plus the "+ covariates" variants, which would duplicate their x, y versions
EXCLUDE["sic97n"] = set(EXCLUDE.get("sic97", set())) | {"CoordCovMLP", "DeepKriging", "DeepKrigingPaper"}


# ---------------------------------------------------------------- GPU option for the graph networks (GCN, GCNLabel)
# The GCN / GCNLabel results on MODIS, simulated MODIS and the KAUST keys were run on GPUs with exactly this code (record, driver
# and environment in cluster/gcn_gpu/). fit, _inputs and predict place the graph, features,
# labels and networks on cuda when a GPU is visible; the algorithm is the CPU code above line for line, and without a GPU
# fit falls back to that code unchanged (_inputs and predict are then identical to it). On a GPU the masked-label draws
# come from the CUDA generator and CUDA kernels are not bitwise deterministic, so a rerun reproduces the stored scores
# closely but not to the last digit. Kept as run: _cpu_fit is main's already-wrapped fit, so on the full-information keys
# the CPU fallback sets the covariate reference twice, with the same rows.
_cpu_fit = GCN.fit


def _gcn_inputs(self, known_idx, known_y):
    import torch
    X = self.Xs.clone()
    if self.label_input:
        lab = torch.zeros(len(X), 2, device=X.device)
        if known_idx is not None:
            lab[known_idx, 0] = known_y; lab[known_idx, 1] = 1.0
        X = torch.cat([X, lab], 1)
    return X


def _gcn_fit(self, d):
    import torch
    if not torch.cuda.is_available():
        return _cpu_fit(self, d)
    dv = torch.device("cuda")
    self.G = build_graph(); Ah = self.G["Ahat"]
    self.A = torch.sparse_coo_tensor(np.vstack([Ah.row, Ah.col]), Ah.data, Ah.shape, dtype=torch.float32,
                                     check_invariants=False).coalesce().to(dv)
    X = self.G["X"]
    self.Xs = torch.tensor((X - X.mean(0)) / (X.std(0) + 1e-9), dtype=torch.float32, device=dv)
    z = d["lz"].to_numpy(); self.zm, self.zs = z.mean(), z.std()
    self.tr_nodes = torch.tensor(self._nodes(d), device=dv)
    self.tr_y = torch.tensor((z - self.zm) / self.zs, dtype=torch.float32, device=dv)
    p = self.Xs.shape[1] + (2 if self.label_input else 0)
    rng = np.random.default_rng(0); self.nets, self.noise = [], []; n = len(z)
    for mbr in range(self.members):
        torch.manual_seed(mbr)
        perm = rng.permutation(n); nv = max(10, int(0.15 * n))
        va, tr = torch.tensor(perm[:nv], device=dv), torch.tensor(perm[nv:], device=dv)
        net = self._net(p).to(dv)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_state, wait = np.inf, None, 0
        for ep in range(self.epochs):
            net.train(); opt.zero_grad()
            if self.label_input:
                msk = torch.rand(len(tr), device=dv) < 0.5; vis, tgt = tr[~msk], tr[msk]
            else:
                vis, tgt = tr[:0], tr
            out = net(self._inputs(self.tr_nodes[vis], self.tr_y[vis]), self.A)
            loss = ((out[self.tr_nodes[tgt]] - self.tr_y[tgt]) ** 2).mean(); loss.backward(); opt.step()
            if ep % 5: continue
            net.eval()
            with torch.no_grad():
                vis = tr if self.label_input else tr[:0]
                out = net(self._inputs(self.tr_nodes[vis], self.tr_y[vis]), self.A)
                vl = ((out[self.tr_nodes[va]] - self.tr_y[va]) ** 2).mean().item()
            if vl < best - 1e-5:
                best, wait = vl, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait > self.patience: break
        net.load_state_dict(best_state); net.eval(); self.nets.append(net); self.noise.append(best)
    return self


def _gcn_predict(self, d):
    import torch
    idx = self._nodes(d)
    with torch.no_grad():
        Xin = self._inputs(self.tr_nodes, self.tr_y) if self.label_input else self._inputs(None, None)
        P = np.stack([n(Xin, self.A).cpu().numpy()[idx] for n in self.nets])
    return P.mean(0) * self.zs + self.zm, (P.var(0) + np.mean(self.noise)) * self.zs ** 2


GCN.fit, GCN._inputs, GCN.predict = _gcn_fit, _gcn_inputs, _gcn_predict
_wrap_full_information(GCN)  # main's full-information wrapper (covariate reference on the kaust3a*f keys), re-applied

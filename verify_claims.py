#!/usr/bin/env python3
"""Check every quantitative claim of the paper listed in claims.yaml.

For each claim it (a) recomputes the number from the stored results (scores in results*/<ds>/metrics.csv and
uq_metrics.csv, tuning records in results_tuned/<ds>/tuning/*.json, small prediction files, the published leaderboards in
data/, the generated tables in paper/tables/) and checks it against the value stated in the paper within the stated
rounding, and (b) checks that the quoted sentence still occurs in the .tex file and still shows the number.

Usage
  python3 verify_claims.py                  # all claims, pass/fail table, exit code 1 on any failure
  python3 verify_claims.py --only ID [ID..] -v   # selected claims, with expression, computed value and source
  python3 verify_claims.py --list           # ids and locations
  python3 verify_claims.py --predictions ROOT    # also recompute every stored holdout score from the per-location
                                            # prediction files under ROOT/results_best/<ds>/cache (L1 check)
Dependencies: numpy, pandas, scipy, pyyaml. Runs in a few seconds; no models are fitted.

Each claim's `expr` is a Python expression evaluated with the helper functions defined below (S, best, rel, rank, ...).
claims.yaml is part of the repository and trusted; do not point this script at a manifest you have not read.
"""
import argparse, ast, glob, json, math, os, re, sys
import numpy as np, pandas as pd, yaml
from scipy.stats import spearmanr

H = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(H, *a)
PROTO = yaml.safe_load(open(P("protocol.yaml")))
ENT = {e["class"]: e for e in PROTO["entrants"]}
BY_NAME = {e["name"]: e["class"] for e in PROTO["entrants"]}
BOARDS = {b["dataset"]: b for b in PROTO["leaderboards"]}
SETS = {"blind": "results_best", "bestof": "results_bestof", "default": "results2", "tuned": "results_tuned"}
ALL = list(BOARDS)  # all twenty-nine leaderboards (protocol.yaml)
K1 = [d for d in ALL if d.startswith("kaust21")]  # first KAUST competition (KAUST1)
HS = ["heatonsim"]  # the simulated dataset of Heaton et al. (2019)
COMP = [d for d in ALL if d not in K1 + HS]  # the ten leaderboards of the other four competitions
SIM = [d for d in ALL if d.startswith("kaust")] + HS  # the simulated leaderboards
KAUST = [d for d in COMP if d.startswith("kaust")]  # KAUST2
KGP = "Kriging & GPs"
NINE = [d for d in COMP if d != "heaton"]
_cache = {}


def memo(f):
    def g(*a):
        k = (f.__name__,) + a
        if k not in _cache: _cache[k] = f(*a)
        return _cache[k]
    g.__name__ = f.__name__; g.__doc__ = f.__doc__
    return g


# ---------------------------------------------------------------- published leaderboards
def _heaton():
    src = open(P("paper", "make_tables_data.py")).read()
    return ast.literal_eval(re.search(r"HEATON = (\[.*?\])\n", src, re.S).group(1))


@memo
def published(ds, metric=None):
    """Published scores of the original entries, in display units (SIC97 in mm)."""
    metric = metric or BOARDS[ds]["metric"]
    if ds == "sic97":
        e = pd.read_csv(P("data", "sic97", "entries.csv")); e = e[e.when == 1997]
        return [v / 10 for v in e[metric]]
    if ds.startswith("sic2004"):
        e = pd.read_csv(P("data", "sic2004", "table4_results.csv"))
        return list(e[f"{metric}{1 if ds == 'sic2004' else 2}"])
    if ds == "heaton":
        return [h[{"MAE": 1, "RMSE": 2, "CRPS": 3, "COV95": 4}[metric]] for h in _heaton()]
    if ds == "heatonsim":
        return list(pd.read_csv(P("data", "heaton_sim", "leaderboard.csv"))[metric])
    if ds in K1:
        sub, col = ("2a", f"dataset0{ds[-1]}") if ds.startswith("kaust21ng") else ("1b", f"dataset{ds[-2:]}")
        return list(pd.read_csv(P("data", "kaust2021", f"leaderboard_{sub}.csv"))[col].dropna())
    k = ds[5:]
    return list(pd.read_csv(P("data", "kaust", f"leaderboard_{k[:2]}.csv"))[k])


def winner(ds, metric=None):
    return min(published(ds, metric))


def rank(x, ds, metric=None):
    """1 + number of published entries with a strictly better score."""
    return 1 + sum(e < x for e in published(ds, metric))


def rel(x, ds, ref=None):
    """Per cent above the winner's published score (or above ref)."""
    return 100 * (x / (winner(ds) if ref is None else ref) - 1)


def true_model(ds):
    return BOARDS[ds]["true_model_rmse"]


# ---------------------------------------------------------------- stored scores
def applies(cls, ds):
    """Entrant cls is run on ds (protocol.yaml scope/excluded; mirrors models.applies)."""
    e = ENT[cls]; return ds in e.get("scope", ALL) and ds not in e.get("excluded", [])


@memo
def metrics(s, ds):
    M = pd.read_csv(P(SETS[s], ds, "metrics.csv"))
    M = M[M.model.isin(BY_NAME) & M.model.map(lambda n: applies(BY_NAME.get(n, "IDW"), ds))].copy(); M["cls"] = M.model.map(BY_NAME); M["family"] = M.cls.map(lambda c: ENT[c]["family"])
    return M


@memo
def uq(s, ds):
    U = pd.read_csv(P(SETS[s], ds, "uq_metrics.csv"))
    U = U[(U.track == "native") & U.model.isin(BY_NAME) & U.model.map(lambda n: applies(BY_NAME.get(n, "IDW"), ds))].copy()
    U["cls"] = U.model.map(BY_NAME); U["family"] = U.cls.map(lambda c: ENT[c]["family"]); return U


def _scale(ds):
    return 0.1 if ds == "sic97" else 1.0


def S(s, ds, cls, metric=None, scheme="holdout"):
    """Score of model `cls` in result set s (blind | bestof | default) on dataset ds, display units."""
    M = metrics(s, ds); col = (metric or (BOARDS[ds]["metric"] if ds in BOARDS else "RMSE")) + "_mean"
    r = M[(M.cls == cls) & (M.scheme == scheme)]
    if r.empty: raise KeyError(f"{cls} not in {SETS[s]}/{ds}/metrics.csv ({scheme})")
    return float(r[col].iloc[0]) * _scale(ds)


def table(s, ds, metric=None, scheme="holdout", family=None, exclude=(), exclude_family=()):
    """Sorted list of (cls, score) for the entrants on ds."""
    M = metrics(s, ds); col = (metric or (BOARDS[ds]["metric"] if ds in BOARDS else "RMSE")) + "_mean"
    M = M[(M.scheme == scheme) & ~M.cls.isin(exclude) & ~M.family.isin(exclude_family)]
    if family: M = M[M.family == family]
    return sorted(((c, float(v) * _scale(ds)) for c, v in zip(M.cls, M[col]) if np.isfinite(v)), key=lambda t: t[1])


def best(s, ds, **kw):
    return table(s, ds, **kw)[0]


def place(s, ds, cls, metric=None, scheme="holdout"):
    """1-based position of cls among our entrants (no published entries)."""
    return [c for c, _ in table(s, ds, metric, scheme)].index(cls) + 1


def n_models(s, ds, scheme="holdout"):
    return len(table(s, ds, scheme=scheme))


def cov(s, ds, cls, scheme="holdout"):
    """Coverage (%) of the native central 90% interval."""
    U = uq(s, ds); r = U[(U.cls == cls) & (U.scheme == scheme)]
    return 100 * float(r.Cov90.iloc[0])


def crps(s, ds, cls, scheme="holdout"):
    U = uq(s, ds); return float(U[(U.cls == cls) & (U.scheme == scheme)].CRPS.iloc[0])


def secs(s, ds, cls, scheme="holdout"):
    M = metrics(s, ds); return float(M[(M.cls == cls) & (M.scheme == scheme)].fit_secs.iloc[0])


def disp(cls):
    return ENT[cls]["display"]


def fam(cls):
    return ENT[cls]["family"]


# ---------------------------------------------------------------- tuning records
@memo
def tun(ds, cls):
    return json.load(open(P("results_tuned", ds, "tuning", f"{cls}__holdout_0_0.json")))


def chosen(ds, cls, key):
    return tun(ds, cls)["chosen"].get(key)


def inner(ds, cls):
    r = tun(ds, cls); return r["scores"][r["best"]]


@memo
def tuned_pairs(ds, exclude=()):
    """(cls, selected inner-CV score, test score) for tuned models with >1 configuration (as make_diagnostics.pairs)."""
    out = []
    for j in sorted(glob.glob(P("results_tuned", ds, "tuning", "*__holdout_0_0.json"))):
        m = os.path.basename(j).split("__")[0]
        if m in exclude or m not in ENT: continue
        r = json.load(open(j))
        if len(r["configs"]) < 2 or not np.isfinite(r["scores"][r["best"]]): continue
        out.append((m, r["scores"][r["best"]], S("blind", ds, m) / _scale(ds)))
    return out


def rho(ds, exclude=()):
    p = tuned_pairs(ds, tuple(exclude)); return float(spearmanr([x[1] for x in p], [x[2] for x in p]).correlation)


def n_pairs(ds, exclude=()):
    return len(tuned_pairs(ds, tuple(exclude)))


DKP_KMEANS = ()  # both MODIS DeepKriging-P entries are tuned on the cloud-mask folds


def ratios(ds="heaton", exclude=DKP_KMEANS):
    return {m: a / b for m, a, b in tuned_pairs(ds, tuple(exclude))}


def best_initial(s, ds, **kw):
    """Best entry when the entrants added after the first scoring are left out."""
    late = tuple(c for c, e in ENT.items() if e["added"] != "initial")
    return best(s, ds, exclude=tuple(kw.pop("exclude", ())) + late, **kw)


FM_DEFAULTS = {"TabPFN": {"n_estimators": 8, "context": 10000}, "TabICL": {"n_estimators": 8, "context": 20000},
               "TabPFN35": {"n_estimators": 8, "context": 50000}}   # models.py class defaults (TabICL: its own default, 8)


def _fm_configs(cls, rec):
    return [dict(FM_DEFAULTS[cls], **c) for c in rec["configs"]]


def fm_configs(cls="TabPFN", ds="heaton", effective=False):
    """(scored, distinct) numbers of configurations of a tabular foundation model; effective=True caps the context at
    the training-set size (beyond it, the whole training set is the context)."""
    rec = tun(ds, cls); cs = _fm_configs(cls, rec); n = BOARDS[ds]["n_train"] if ds in BOARDS else 10 ** 9
    key = lambda c: (c["n_estimators"], min(c["context"], n) if effective else c["context"])
    return len(cs), len({key(c) for c in cs})


def tabicl_member_effect(datasets=None):
    """Largest relative difference between inner-CV scores of TabICL configurations that differ only in n_estimators
    (over all tuning records of the datasets)."""
    out = 0.0
    for d in datasets or [x for x in COMP if BOARDS[x]["n_train"] > 20000]:
        for j in glob.glob(P("results_tuned", d, "tuning", "TabICL__*.json")):
            r = json.load(open(j)); cs = [(c["context"], v) for c, v in zip(_fm_configs("TabICL", r), r["scores"])]
            for i, (ci, a) in enumerate(cs):
                for cj, b in cs[i + 1:]:
                    if ci == cj: out = max(out, abs(a - b) / abs(a))
    return out


def deepspat_fallback(ds):
    """Per-fold learning-rate scale used by deepspat (results2/<ds>/deepspat_fallback.txt): {fold: '1' | '0.1' | 'failed'}."""
    f = P("results2", ds, "deepspat_fallback.txt")
    if not os.path.exists(f): return {}
    return dict(l.split("\t") for l in open(f).read().splitlines() if l and not l.startswith("#"))


def deepspat_failed_note(ds):
    f = P("results2", ds, "deepspat_failed.txt"); return open(f).read() if os.path.exists(f) else ""


def single_blind(ds, without=()):
    """The tuned model with the lowest selected inner-CV score (as Supporting Information Figure S2, make_leaderboard_fig.py): (cls, test score)."""
    cand = []
    for j in glob.glob(P("results_tuned", ds, "tuning", "*__holdout_0_0.json")):
        m = os.path.basename(j).split("__")[0]
        if m not in ENT or m in without: continue
        r = json.load(open(j)); cv = r["scores"][r["best"]]
        if np.isfinite(cv): cand.append((cv, m))
    cv, m = min(cand); return m, S("blind", ds, m)


def single_blind_without(ds, *cls):
    """Single blind submission had the given entrants not been added."""
    return single_blind(ds, cls)


KB = [k["dataset"] for k in PROTO["supplementary_leaderboards"]["keys"]]  # KAUST2 1b and 3b (Supporting Information only)


def kb(ds):
    """KAUST2 1b/3b: (metrics of our default entries without baselines and failures, published values, winner)."""
    col = ds[5:].rstrip("f")
    pub = pd.read_csv(P("data", "kaust", f"leaderboard_{col[:2]}.csv"))[col].dropna().to_numpy()
    m = pd.read_csv(P("results2", ds, "metrics.csv"))
    m = m[(m.scheme == "holdout") & m.RMSE_mean.notna()].assign(cls=lambda x: x.model.map(BY_NAME))
    m = m[m.cls.map(fam) != "Baselines"].sort_values("RMSE_mean")
    return m, pub, pub.min()


# predictors that use only the coordinates (on SIC97 their runs with and without elevation differ only by run-to-run noise)
COORD_ONLY = {"IDW", "OrdinaryKriging", "CoordMLP", "DeepKrigingCoordsOnly", "DeepKrigingPaperCoordsOnly"}


def tied(ds):
    """Our best entry ties the original winner under the tie rule (paper/tierank.py)."""
    sys.path.insert(0, P("paper")); from tierank import tie_rank
    return tie_rank(best("blind", ds)[1], list(published(ds)), ds) == "=1"


def capped_counts():
    """Configurations stopped by the 20-hour cap per predictor, over the chosen tuning record of each entry on the 29 leaderboards."""
    import collections
    keys = set(BOARDS)  # the entries: results_tuned/<board> holds the chosen record of each predictor (covariate variants copied there)
    c = collections.Counter()
    for f in glob.glob(P("results_tuned", "*", "tuning", "*__holdout_0_0.json")):
        ds = f.split(os.sep)[-3]; m = os.path.basename(f).split("__")[0]
        if ds not in keys: continue
        r = json.load(open(f))
        c[m] += sum(1 for e, s in zip(r["errors"], r["scores"]) if (s is None or s == float("inf")) and "20-hour" in str(e))
    return c


def sic97_elevation():
    """SIC97 elevation choice per predictor that can use it: {cls: (kept, test change of the other choice, %)}. The record
    not chosen is in results_alternatives/sic97 (chosen without elevation) or results_tuned/sic97n (chosen with)."""
    import numpy as np
    s = lambda f: (lambda r: r["scores"][r["best"]])(json.load(open(f)))
    t = lambda f: (lambda d: float(np.sqrt(((d.obs - d.pred) ** 2).mean())))(pd.read_csv(f, usecols=["obs", "pred"]))
    out = {}
    for e in json.load(open(P("results_tuned", "sic97", "choices.json"))):
        m = e["model"]; n = P("results_tuned", "sic97n", "tuning", f"{m}__holdout_0_0.json")
        if m == "DeepSpat":
            out[m] = (False, float("nan")); continue  # chosen without elevation (results_dspilot/sic97n)
        cur = P("results_tuned", "sic97", "tuning", f"{m}__holdout_0_0.json")
        if not os.path.exists(n) or m in COORD_ONLY: continue  # no choice: needs the covariate, or never uses it
        alt = P("results_alternatives", "sic97", "tuning", f"{m}__holdout_0_0.json")
        wo, w = s(n), (s(alt) if os.path.exists(alt) and s(cur) == s(n) else s(cur))
        if abs(w - wo) <= 1e-6 * wo: continue  # elevation not used by this predictor
        kept = w < wo
        other = P("results_tuned", "sic97n", "cache", f"{m}__holdout_0_0.csv") if kept else P("results_alternatives", "sic97", "cache", f"{m}__holdout_0_0.csv")
        out[m] = (kept, 100 * (t(other) / t(P("results_tuned", "sic97", "cache", f"{m}__holdout_0_0.csv")) - 1))
    return out


def n_configs(cls_filter=None, boards=None):
    """Set of numbers of configurations over the tuning records of the given leaderboards (default: the ten)."""
    out = set()
    for ds in (boards or COMP):
        for j in glob.glob(P("results_tuned", ds, "tuning", "*__holdout_0_0.json")):
            m = os.path.basename(j).split("__")[0]
            if cls_filter and not cls_filter(m): continue
            out.add(len(json.load(open(j))["configs"]))
    return sorted(out)


def worse_after_tuning(ds="heaton"):
    """Tuned models whose blind (tuned) test score is worse than their default (choice.csv)."""
    C = pd.read_csv(P("results_best", "choice.csv")); C = C[(C.dataset == ds) & (C.scheme == "holdout") & C.tuned.notna()]
    return sorted(m for m, a, b in zip(C.model, C.default, C.tuned) if b > a + 1e-12 and m in ENT)


# ---------------------------------------------------------------- archived first-round results
@memo
def archive(name):
    return pd.read_csv(P("results_archive", name))


def kmeans(cls, col="test_rmse"):
    A = archive("heaton_kmeans_tuning.csv"); return A[A.model == cls][col].iloc[0]


def kmeans_chosen(cls, key):
    return json.loads(kmeans(cls, "chosen"))[key]


def rho_kmeans():
    A = archive("heaton_kmeans_tuning.csv"); A = A[(A.n_configs > 1) & A.test_rmse.notna()]
    return float(spearmanr(A.inner_cv, A.test_rmse).correlation), len(A)


def random_context(ds, cls="TabICL"):
    A = archive("round1_random_context.csv"); return float(A[(A.dataset == ds) & (A.model == cls)].test_rmse.iloc[0])


# ---------------------------------------------------------------- generated tables
def _cells(line):
    """Cells of a table row (any dagger marks removed)."""
    return [re.sub(r"\$\^\\d?dagger\$", "", c).strip() for c in line.split(r"\\")[0].split("&")]


@memo
def boot_rows():
    """Rows of the bootstrap table, every column (paper/tables/bootstrap_rows.csv, written by make_bootstrap.py)."""
    def iv(s):
        a, b = re.search(r"\[([^,]+),\s*([^\]]+)\]", s).groups(); return float(a), float(b)
    clean = lambda m: re.sub(r"\$\^\\d?dagger\$", "", str(m)).strip()
    out = {}
    for r in pd.read_csv(P("paper", "tables", "bootstrap_rows.csv"), dtype=str).itertuples():
        out[r.leaderboard] = dict(kgp=clean(r.kgp), kgp_rel=float(r.kgp_rel), kgp_ci=iv(r.kgp_ci), other=clean(r.other),
                                  other_rel=float(r.other_rel), other_ci=iv(r.other_ci), paired=float(r.paired), paired_ci=iv(r.paired_ci),
                                  ex_model=clean(r.ex_model), ex_paired=float(r.ex_paired), ex_ci=iv(r.ex_ci), detectable=float(r.detectable))
    return out


BOOT_LABEL = {"sic97": "SIC97", "sic2004": "SIC2004 routine", "sic2004e": "SIC2004 emergency", "heaton": "MODIS",
              "kaust1a1": "KAUST2 1a-1", "kaust1a2": "KAUST2 1a-2", "kaust3a1z1": "KAUST2 3a-1 $Z_1$", "kaust3a1z2": "KAUST2 3a-1 $Z_2$",
              "kaust3a2z1": "KAUST2 3a-2 $Z_1$", "kaust3a2z2": "KAUST2 3a-2 $Z_2$",
              "kaust21ng1": "KAUST1 2a NG1", "kaust21ng2": "KAUST1 2a NG2", "kaust21g03": "KAUST1 1b G3", "kaust21g08": "KAUST1 1b G8",
              "kaust21g11": "KAUST1 1b G11", "kaust21g16": "KAUST1 1b G16", "heatonsim": "MODIS simulated",
              **{f"kaust21g{i:02d}": f"KAUST1 1b G{i}" for i in (1, 2, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15)}}
K1G = [f"kaust21g{i:02d}" for i in range(1, 17)]  # the Gaussian fields of KAUST1 1b reported (= models.K1B)


def boot(ds, key):
    return boot_rows()[BOOT_LABEL[ds]][key]


@memo
def bootblocks():
    out = {}
    for line in open(P("paper", "tables", "bootblocks.tex")):
        c = _cells(line)
        if len(c) == 3 and c[0].isdigit():  # Blocks & KED vs SPDE & GCN-L vs KED (paired)
            out[int(c[0])] = [tuple(float(v) for v in re.findall(r"[-+]\d+\.\d+", x)) for x in c[1:]]
    return out


def gen_table(name):
    return open(P("paper", "tables", name)).read()


# ---------------------------------------------------------------- data
@memo
def data(ds):
    if ds == "heaton":
        h = pd.read_csv(P("data", "heaton", "all_sat_temps.csv"))
        d = h.dropna(subset=["TrueTemp"]).reset_index(drop=True)
        return d.assign(split=np.where(d.MaskTemp.notna(), "train", "test"))
    if ds.startswith("sic2004"):
        col = "dayx" if ds == "sic2004" else "joker"
        tr, te = pd.read_csv(P("data", "sic2004", "sic_val.csv")), pd.read_csv(P("data", "sic2004", "sic_test.csv"))
        return pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True).assign(lz=lambda d: d[col])
    if ds == "sic97":
        return pd.concat([pd.read_csv(P("data", "classic", "sic97_train.csv")).assign(split="train"),
                          pd.read_csv(P("data", "classic", "sic97_test.csv")).assign(split="test")], ignore_index=True)
    sub, k = ds[5:7], int(ds[7])
    tr, te = (pd.read_csv(P("data", "kaust", f"{sub}_{k}_{s}.csv")) for s in ("train", "test"))
    return pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)


def n_split(ds, split):
    return int((data(ds).split == split).sum())


def n_published(ds):
    return len(published(ds))


@memo
def pred(s, ds, cls):
    """Per-location test predictions (only stored in the repository for the small leaderboards)."""
    src = {"blind": "results_tuned" if ENT[cls].get("tuned") else "results2", "default": "results2", "tuned": "results_tuned"}[s]
    return pd.read_csv(P(src, ds, "cache", f"{cls}__holdout_0_0.csv"))


def release_stations(ds="sic2004e", thr=600):
    d = data(ds); return d[d.lz > thr]


def pred_at_release(s, cls, ds="sic2004e", thr=600):
    p = pred(s, ds, cls); return p[p.obs > thr].pred


@memo
def gaps():
    """Connected components of the MODIS test pixels on the 500 x 300 grid: (number, largest)."""
    from scipy import ndimage
    h = pd.read_csv(P("data", "heaton", "all_sat_temps.csv"))
    lat, lon = np.sort(h.Lat.unique()), np.sort(h.Lon.unique()); G = np.zeros((len(lat), len(lon)), bool)
    t = h[h.TrueTemp.notna() & h.MaskTemp.isna()]
    G[np.searchsorted(lat, t.Lat), np.searchsorted(lon, t.Lon)] = True
    lab, n = ndimage.label(G); return n, int(np.bincount(lab.ravel())[1:].max())


@memo
def cloud_fold_fractions(n=5, seed=0):
    """Share of MODIS training pixels held out by each cloud-mask inner fold (tune.cloud_folds, re-implemented)."""
    h = pd.read_csv(P("data", "heaton", "all_sat_temps.csv"))
    lat, lon = np.sort(h.Lat.unique()), np.sort(h.Lon.unique()); G = np.zeros((len(lat), len(lon)), bool)
    G[np.searchsorted(lat, h.Lat), np.searchsorted(lon, h.Lon)] = h.MaskTemp.isna().to_numpy()
    tr = h[h.MaskTemp.notna()]; i, j = np.searchsorted(lat, tr.Lat.to_numpy()), np.searchsorted(lon, tr.Lon.to_numpy())
    rng, f = np.random.default_rng(seed), []
    while len(f) < n:
        Hm = np.roll(G, (int(rng.integers(G.shape[0])), int(rng.integers(G.shape[1]))), axis=(0, 1))
        if rng.random() < 0.5: Hm = Hm[::-1]
        if rng.random() < 0.5: Hm = Hm[:, ::-1]
        hide = Hm[i, j]
        if 0.1 < hide.mean() < 0.5: f.append(100 * hide.mean())
    return f


# ---------------------------------------------------------------- protocol consistency
def space_matches():
    """protocol.yaml search spaces == tune.py SPACE (tune.py's literal block is executed in isolation)."""
    src = open(P("tune.py")).read()
    block = src[src.index("MLP = {"):src.index("COMPETITION =")]
    ns = {}; exec(block, {}, ns); SPACE = ns["SPACE"]
    sp = PROTO["tuning"]["search_spaces"]; sh = sp["_shared"]
    norm = lambda d: json.dumps({k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in d.items()}, sort_keys=True)
    def expand(v):
        if isinstance(v, dict): return v
        out = {}
        for part in v.split("(")[0].split("+"):
            part = part.strip()
            if part in sh: out.update(sh[part])
            elif part.startswith("{"):
                part = part.replace("VGM.vmodel", json.dumps(sh["VGM"]["vmodel"]))
                out.update(yaml.safe_load(part))
        return out
    bad = [k for k in SPACE if k not in sp or norm(expand(sp[k])) != norm(SPACE[k])]
    if bad: print("  search spaces differ for:", bad)
    return not bad


def bootstrap_constants():
    src = open(P("paper", "make_bootstrap.py")).read()
    nb, nblk = map(int, re.search(r"NB, NBLK, rng = (\d+), (\d+)", src).groups())
    return nb == PROTO["bootstrap"]["resamples"] and nblk == PROTO["bootstrap"]["blocks"]


def n_entrants():
    return len(PROTO["entrants"])


def families():
    return sorted({e["family"] for e in PROTO["entrants"]})


def cov_of(cls, ds):
    U = uq("blind", ds); U = U[(U.scheme == "holdout") & (U.cls == cls)]; return float(U.Cov90.iloc[0])


def cov_by_family(dss):
    """Median, min and max coverage of the native 90% intervals per family over the entrants on the given leaderboards
    (baselines and the deep compositional GP excluded)."""
    rows = []
    for d in dss:
        U = uq("blind", d); U = U[(U.scheme == "holdout") & (U.family != "Baselines") & (U.cls != "DeepSpat")]
        rows += list(zip(U.family, U.Cov90))
    D = pd.DataFrame(rows, columns=["f", "c"])
    return {f: {"med": 100 * g.c.median(), "min": 100 * g.c.min(), "max": 100 * g.c.max()} for f, g in D.groupby("f")}



def dspilot_gain(ds):
    """Deepspat pilot (results_dspilot): best inner-CV score of configurations 0-8 relative to configuration 0 (%),
    from the partial records (one per finished configuration; non-finite = not completed)."""
    import glob as _g
    sc = {}
    for f in _g.glob(P("results_dspilot", ds, "tuning", "partial", "DeepSpat__holdout_0_0", "*.json")):
        x = json.load(open(f))[0]
        if x is not None and np.isfinite(x): sc[int(os.path.basename(f)[:-5])] = x
    return 100 * (min(sc.values()) / sc[0] - 1)


def capped(ds, model):
    """Configurations stopped by the 20-hour cap (or, on MODIS, killed before it), from the tuning record messages."""
    f = P("results_tuned", ds, "tuning", f"{model}__holdout_0_0.json")
    if not os.path.exists(f): return 0
    return len(re.findall(r"not completed: configuration \d+ stopped after", open(f).read()))

def entrants_match_results():
    """On every leaderboard and classical dataset, the applicable entrants (protocol.yaml) are exactly the models
    scored in results_best."""
    bad = []
    for ds in ALL:
        have = set(pd.read_csv(P("results_best", ds, "metrics.csv")).model.map(BY_NAME).dropna())
        want = {c for c in ENT if applies(c, ds)}
        if want - have: bad.append((ds, "missing", sorted(want - have)))
    if bad: print("  ", bad)
    return not bad


# ---------------------------------------------------------------- checking
def _norm(s):
    return re.sub(r"\s+", " ", s).strip()


@memo
def tex(path):
    return _norm(open(P(path)).read())


def spellings(v):
    """Ways the number may be written in the .tex: as in the manifest (sign dropped), with or without {,}."""
    s = str(abs(v)) if not isinstance(v, int) else f"{abs(v):,}"
    return {s, s.replace(",", "{,}"), s.replace(",", "")}



def dspilot_counts():
    """deepspat tuning records (results_dspilot/<key>/tuning/DeepSpat__holdout_0_0.json, 20 configurations each):
    (configurations, stopped by the 20-hour cap, failed, keys with a failure, keys where the selected configuration is
    not the default, keys)."""
    n = cap = fail = beat = keys = 0; failed = set()
    for f in sorted(glob.glob(P("results_dspilot", "*", "tuning", "DeepSpat__holdout_0_0.json"))):
        d = json.load(open(f)); keys += 1; ds = f.split(os.sep)[-3]
        for s, e in zip(d["scores"], d["errors"]):
            n += 1
            if isinstance(s, (int, float)) and math.isfinite(s): continue
            if "20-hour cap" in (e or ""): cap += 1
            else: fail += 1; failed.add(ds)
        beat += d["best"] != 0
    return n, cap, fail, ",".join(sorted(failed)), beat, keys


CERRA_KEYS = [("sparse2", "A10"), ("sparse2", "A30"), ("sparse05", "A10"), ("sparse05", "A30")]


@memo
def _cerra(name):
    return json.load(open(P("data", "cerra_pilot", name)))


def _cerra_entry(J, task, arch, metric, key, field):
    B = J[task]["Z"] if arch == "Z" else J[task][arch]
    rk = "rk" if arch == "Z" else (B["rmse_ref"] if metric == "RMSE" else B["prob_ref"])   # the reference chosen on validation
    assert B[metric][rk][field].startswith("reference"); ref = B[metric][rk]["score"]; e = B[metric][key]
    lo, hi = (float(x) for x in re.findall(r"[0-9.]+", e[field])[1:3])
    return e["score"] / ref, lo, hi


def cerra(task, arch, metric, key):
    """Pilot competition, 983 test days of 2021-2025: (ratio to the reference, lower, upper 95% limit) under the design's
    primary intervals (day-level paired bootstrap; data/cerra_pilot/scores_ext_days_qs.json, field "days"; CRPS of the
    quantile methods by the quantile score). The ratio is recomputed from the two scores; the limits are those printed by
    the scoring (3 decimals)."""
    return _cerra_entry(_cerra("scores_ext_days_qs.json"), task, arch, metric, key, "days")


def cerra_block(task, arch, metric, key):
    """As cerra(), with the design's secondary block-bootstrap intervals (scores_ext.json for the RMSE, scores_ext_qs.json
    for the CRPS and Brier scores)."""
    return _cerra_entry(_cerra("scores_ext.json" if metric == "RMSE" else "scores_ext_qs.json"), task, arch, metric, key, "txt")


def cerra_cells(metric, arch="A10"):
    """Share (%) of the land cells where diffusion beats the best kriging, task sparse2 (data/cerra_pilot/percell_sparse2.npz)."""
    Z = np.load(P("data", "cerra_pilot", "percell_sparse2.npz"))
    r = (Z[f"crps_diffusion_{arch}"] / Z[f"crps_cgsk_{arch}"]) if metric == "CRPS" else (Z[f"mse_diffusion_{arch}"] / Z[f"mse_skarchive_{arch}"])
    return 100 * float((r < 1).mean())


def check(c):
    msgs, ok = [], True
    # (b) the quote is still in the paper and still shows the number
    t = tex(c["file"]); q = _norm(c["quote"])
    if q not in t: ok = False; msgs.append("quote not found in " + c["file"])
    vals = c["value"] if isinstance(c["value"], list) else [c["value"]]
    shown = c.get("shown", "auto")
    if shown == "auto":
        shown = [spellings(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    elif shown is None:
        shown = []
    elif not isinstance(shown, list):
        shown = [shown]
    for s in shown:
        alts = s if isinstance(s, set) else {str(s)}
        if not any(x in q for x in alts): ok = False; msgs.append(f"'{sorted(alts)[0]}' not in quote")
    # (a) recomputation
    try:
        got = eval(c["expr"], {**globals(), "np": np, "pd": pd})
    except Exception as e:
        return False, None, msgs + [f"error: {type(e).__name__}: {e}"]
    gots = list(got) if isinstance(got, (list, tuple)) else [got]
    if len(gots) != len(vals): return False, got, msgs + ["length mismatch"]
    for k, (v, g) in enumerate(zip(vals, gots)):
        if isinstance(v, bool) or isinstance(v, str):
            if g != v: ok = False; msgs.append(f"expected {v!r}, got {g!r}")
            continue
        if "tol" in c: tol = c["tol"]
        elif c.get("decimals") is not None:  # one rounding for all values, or one per value
            d = c["decimals"][k] if isinstance(c["decimals"], list) else c["decimals"]
            tol = 0.5 * 10 ** -d + 1e-9 * max(1, abs(v))
        else: tol = 1e-9
        if c.get("bound") == "max":
            if not g <= v + tol: ok = False; msgs.append(f"{g:.6g} exceeds {v}")
        elif c.get("bound") == "min":
            if not g >= v - tol: ok = False; msgs.append(f"{g:.6g} below {v}")
        elif not (isinstance(g, (int, float, np.floating, np.integer)) and abs(float(g) - v) <= tol):
            ok = False; msgs.append(f"stated {v}, recomputed {g if isinstance(g, str) else f'{float(g):.6g}'}")
    return ok, got, msgs


def check_predictions(root):
    """L1: recompute each stored holdout score from the per-location predictions."""
    bad = n = 0
    for ds in ALL:
        M = metrics("blind", ds); col = BOARDS[ds]["metric"]
        for cls, v in zip(M[M.scheme == "holdout"].cls, M[M.scheme == "holdout"][col + "_mean"]):
            f = os.path.join(root, "results_best", ds, "cache", f"{cls}__holdout_0_0.csv")
            if not os.path.exists(f): print("  missing", f); bad += 1; continue
            d = pd.read_csv(f, usecols=["obs", "pred"]); e = d.obs - d.pred
            s = e.abs().mean() if col == "MAE" else np.sqrt((e ** 2).mean()); n += 1
            if abs(s - v) > 1e-9 * max(1, abs(v)): print(f"  {ds} {cls}: metrics {v} vs predictions {s}"); bad += 1
    print(f"predictions -> scores: {n} files checked, {bad} problems"); return bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*"); ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--predictions")
    ap.add_argument("--manifest", default=P("claims.yaml"))
    a = ap.parse_args()
    C = yaml.safe_load(open(a.manifest))["claims"]
    ids = [c["id"] for c in C]; dup = {i for i in ids if ids.count(i) > 1}
    if dup: print("duplicate ids:", dup); return 1
    if a.only: C = [c for c in C if c["id"] in a.only]
    if a.list:
        for c in C: print(f"{c['id']:40s} {c['file']}  \"{_norm(c['quote'])[:70]}\"")
        return 0
    nfail = nskip = 0
    print(f"{'id':42s} {'stated':>18s} {'recomputed':>22s}  result")
    for c in C:
        ok, got, msgs = check(c)
        nfail += not ok; nskip += bool(c.get("not_automated")) and ok
        def short(x):
            if isinstance(x, (list, tuple)): return "[" + ", ".join(short(y) for y in x) + "]"
            if isinstance(x, (float, np.floating)): return f"{x:.6g}"
            return str(x)
        print(f"{c['id']:42s} {short(c['value']):>18s} {short(got):>22s}  {('NOT CHECKED' if c.get('not_automated') else 'PASS') if ok else 'FAIL'}" + ("" if ok else "  " + "; ".join(msgs)))
        if a.verbose:
            print(f"    {c['file']}: \"{_norm(c['quote'])}\"\n    expr: {c['expr']}\n    source: {c.get('source', '')}"
                  f"\n    rounding: {('tolerance ' + str(c['tol'])) if 'tol' in c else c.get('decimals', 'exact')}")
    print(f"\n{len(C) - nfail - nskip} of {len(C) - nskip} checked claims pass, {nfail} fail; {nskip} text-only claims not checked (no script recomputes them)")
    if a.predictions and not check_predictions(a.predictions): nfail += 1
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())

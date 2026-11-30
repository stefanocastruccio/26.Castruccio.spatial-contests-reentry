"""(post hoc check): effective sample size of the 32 retained Gibbs draws of cgsk. The draws were not stored, so
the Gibbs sampling of cgsk.py is rerun, with its code, stored shrinkage (out/cgsk_choices_ARCH.json) and seeds
(default_rng(day index)), on 20 test days (indices round(linspace(0, 195, 20)) of the 196); nothing else changes. For each
day the 32 retained latent draws give the withheld-cell kriging means MU_k = G z_k; per withheld cell the lag-1
autocorrelation of MU_1..MU_32 (cells with zero variance, i.e. no censored observation, are skipped); reported: median
(and quartiles) over all cell-days and ESS = 32 (1 - rho) / (1 + rho) at the median rho. Check: the members rebuilt from
the rerun equal the stored members of those days. Writes out/cgsk_ess_ARCH.json. usage: cgsk_ess.py ARCH"""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); name = sys.argv[1]
src = open(os.path.join(HERE, "cgsk.py")).read(); exec(src[:src.index("\nch = {}")])        # cgsk.py setup, unchanged
fsrc = src[src.index("def predict("):src.index("\nch = {}")]
fsrc = fsrc.replace("def predict(", "def predict_draws(").replace("    return pt, mem, X[d, mi]", "    return MU, mem")
assert "return MU, mem" in fsrc; exec(fsrc)                                                     # same body, returns the draws' MU
sel = np.round(np.linspace(0, len(td) - 1, 20)).astype(int); ch = json.load(open(f"{OUT}/cgsk_choices_{name}.json")); out = {}


def acf1(x):  # x (32, n) -> lag-1 autocorrelation per column (nan where constant)
    xc = x - x.mean(0); den = (xc ** 2).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"): return np.where(den > 1e-20, (xc[:-1] * xc[1:]).sum(0) / den, np.nan)


for task in TASKS:
    a = ch[task]["shrink"]; stored = np.load(f"{OUT}/members_cgsk_{name}_{task}.npy", allow_pickle=True)
    res = Parallel(n_jobs=NJ, backend="multiprocessing")(delayed(predict_draws)(td[i], task, a) for i in sel)
    rho = np.concatenate([acf1(MU) for MU, _ in res]); rho = rho[np.isfinite(rho)]
    diff = max(float(np.abs(mem - np.asarray(stored[i], float)).max()) for (_, mem), i in zip(res, sel))
    r = float(np.median(rho))
    out[task] = dict(shrink=a, days=[int(td[i]) for i in sel], n_cell_days=int(len(rho)), rho1_median=r,
                     rho1_q25=float(np.percentile(rho, 25)), rho1_q75=float(np.percentile(rho, 75)), ess_at_median=32 * (1 - r) / (1 + r),
                     members_max_abs_diff_vs_stored=diff)
    print(name, task, out[task], flush=True)
json.dump(out, open(f"{OUT}/cgsk_ess_{name}.json", "w"), indent=1)

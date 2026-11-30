# Extended test: censored-Gaussian kriging baseline and all wet days of 2019 (owner go-ahead 2026-11-27, "go ahead")

Written and committed before any fit or prediction of this test. Follows `../full_test/` (read its DESIGN.md and, through
it, `../scaling_test/DESIGN.md`); everything not listed here is unchanged: Alpine crop and land cells, tasks `sparse2` and
`sparse05`, mask rule (seed 1000 * day index + 3 / 4), 2018 validation days of the day rule, archives A3 / A10 / A30,
source windows, all trained models and all choices made on validation in ../full_test (shrinkages, EOF K and ridge,
diffusion checkpoints and sampler, borrowed Matern parameters). No retraining and no new choice for any existing method.
2020 is never read. Nothing is chosen by test score.

Motivation (owner discussion 2026-11-27): (i) the CRPS references so far are Gaussian and log-Gaussian kriging, weak
distributions for intermittent rain; (ii) with 24 test days the RMSE intervals are about +-12 %, too wide to separate
differences of a few per cent.

## 1. Test days
All days of 2019 with land-mean precipitation > 2 mm (the threshold of the day rule): 196 days, which include the 24 days
of the earlier tests. Masks by the unchanged rule. Primary results of this test are on the 196 days. Validation days are
unchanged (24 days of 2018).

## 2. New baseline: censored-Gaussian (anamorphosis) archive kriging, `cgsk`, per archive A3 / A10 / A30
Fixed now:
- Wet threshold 0.1 mm. Per land cell, from the archive: dry probability p0 (clipped to [1/(n+1), n/(n+1)]); wet amounts
  (>= 0.1 mm) modelled by a gamma distribution (Thom maximum-likelihood approximation) truncated below at 0.1 mm.
- Normal-score transform: wet y -> z = Phi^-1(p0 + (1 - p0) G(y)); dry -> latent z < c = Phi^-1(p0) (censored).
  Inverse: z -> 0 if Phi(z) <= p0, else the truncated-gamma quantile of (Phi(z) - p0) / (1 - p0).
- Latent field: zero mean, unit variance; correlation = empirical correlation of the archive normal scores, dry values
  imputed by E[Z | Z < c]; shrunk toward the identity, R_a = (1 - a) R + a I.
- Prediction for a day: observed wet cells give z exactly; observed dry cells are censored and sampled by Gibbs sampling
  (univariate truncated normals, start at E[Z | Z < c], 100 burn-in sweeps, then 32 draws every 5 sweeps; seed = day
  index). For draw k the withheld cells get the simple-kriging mean mu_k and variance v (shared); member k =
  back-transform of mu_k + sqrt(v) eps_k (eps independent N(0, 1), same seed). Point prediction: mean over the 32 draws of
  E[y | mu_k, v] (20-node Gauss-Hermite). 32 members as in Addendum P.
- Shrinkage a in {0.01, 0.03, 0.1, 0.3, 0.6}, chosen per archive and task by validation CRPS (as log-scale SK).

## 3. References (choices on validation only)
- RMSE, Part S: kriging reference = the lowest validation RMSE among day-only RK, archive SK and cgsk (per archive and
  task); global linear reference as before.
- CRPS / Brier, Part S: reference = the lower validation CRPS of log-scale archive SK and cgsk.
- Part Z unchanged (day-only RK; with cgsk A3 shown for information next to archive SK A3 and log-scale SK A3).

## 4. Methods re-predicted on the 196 days (stored choices / checkpoints, nothing refitted)
Archive SK and EOF (A3, A10, A30; point and SK members), log-scale SK members, cgsk (new), TabICL with archive features
and with archive SK (point = TabICL mean, members = TabICL quantiles of the same fit; previously two fits with the same
seed), day-only TabICL, day-only RK (point and members), Z2 borrowed-covariance RK (both regions, point and members),
diffusion A3 / A10 / A30 / A30 without SK / Carpathians / Pyrenees (32 samples, sampler of ../full_test, seed 1).
Day-only RK and Z2 draw their 2,000-cell fitting subsets with seed = day index (previously one sequential stream), so
their predictions on the 24 earlier days can differ slightly from the earlier tables.

## 5. Scores
RMSE, fair CRPS (32 members), Brier at 10 and 25 mm; block bootstrap as before (10 k-means blocks per test day, now
1,960 blocks per task; 10,000 resamples; seed 0); decision rule unchanged (beats if the upper 95 % limit < 1). Also
reported, for information only: cgsk on the 24 earlier test days next to the ../full_test tables.

Pre-stated readings: (a) the uncertainty result of ../full_test stands if diffusion beats the CRPS reference (which
now includes cgsk) at A10 or A30 on the 196 days; (b) "complexity pays on the mean" if TabICL or diffusion beats the
RMSE kriging reference at A10 or A30 on the 196 days; (c) zero-shot as before.

## Post-hoc sensitivity (added after the results)
Added on 2026-11-27, after the results of section 5 were known. It changes no choice, no
reference and no stored prediction, and the decision rule of section 5 stays the one that counts; this is information only.
- The per-day k-means blocks of section 5 are now stored (`out/blocks_ext_<task>.npz`); `score_ext.py` reads them and
  reproduces `out/scores_ext.json` byte for byte.
- `score_ext_days.py` recomputes every comparison of `score_ext.py` (same references, same zero-shot section) with
  (a) a paired block bootstrap (method / reference on the same resample of the 1,960 blocks; 10,000 resamples, seed 0) and
  (b) a paired day-level bootstrap (the 196 test days resampled with replacement; 10,000 resamples, seed 0).
  Output `out/scores_ext_days.json` / `.txt`.
- Diagnostics of the block bootstrap for sparse2, diffusion A10 and archive SK A10 (`out/posthoc_diag.json`): median
  block width, the within-day error correlogram (distance where it falls below 0.1) and the lag-1 autocorrelation of the
  daily mean error. Definitions in the docstring of `score_ext_days.py`; summary in `out/posthoc_summary.txt`.
- (2026-11-27, after the results): CRPS of the quantile-member methods by the quantile-score
  approximation (`crps_qs.py`; flag `CRPS=qs` in `score_ext.py` / `score_ext_days.py`), the log-SK validation CRPS recomputed
  the same way (`logsk_val_qs.py`) for the CRPS reference; outputs `out/scores_ext_qs.*`, `out/scores_ext_days_qs.*`,
  summary `out/qs_summary.txt`. The original outputs are unchanged.
- Effective sample size of the retained Gibbs draws of cgsk, from a rerun of its sampling with the stored settings and seeds on 20 test days (`cgsk_ess.py`; `out/posthoc_checks.*`).
- Exact CRPS of the censored (log-)Gaussian predictive distributions compared with the quantile-score approximation (`crps_qs.crps_exact`, `CRPS=exact`; `out/scores_ext_exact.*`, `out/posthoc_checks.*`).

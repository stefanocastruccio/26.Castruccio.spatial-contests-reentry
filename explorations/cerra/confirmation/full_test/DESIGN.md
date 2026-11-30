# Full scaling and zero-shot test (owner request 2026-11-26 23:05 EST, "start full run")

Written and committed before any fit. The final version of `../scaling_test/` (preliminary; read its DESIGN.md for every
definition not repeated here) on the archives of `../FOLLOWUP_REGIONS.md`, now that all data are in (Alps, Carpathians,
Pyrenees: 1985-2019). Code: the scaling test's, copied here with only the changes listed below.

## Unchanged from ../scaling_test (and ../sparse_test)
Alpine 74 x 117 crop, 7,670 land cells; tasks `sparse2` and `sparse05`; the same 24 test days of 2019 and masks; 2018
validation days for every choice; RMSE; CRPS and Brier (10, 25 mm) with 32 members (Addendum P); block bootstrap and
decision rule; source windows of `../scaling_test/windows.json`; methods S1-S5, Z0-Z2 and their settings; the references
(RMSE: kriging = better on validation of day-only RK and S1, global linear = better of S1 and S2; CRPS: log-scale archive
SK; Part Z: day-only RK). 2020 is never read. Nothing is chosen by test score.

## Changes (fixed now, before any fit)
1. Archives (contiguous, ending 2017): A3 = 2015-2017, A10 = 2008-2017, A30 = 1988-2017.
2. Zero-shot sources: training 1988-2017 (the same 30 years as A30), validation = the source's 2018 days by the day rule.
   Z2 source fits on the first wet day of each month of 2014-2017 (48 days).
3. Diffusion sampler: the one chosen on validation in ../scaling_test Deviation 2 (DDIM 250 steps, x0 clip at the
   training archive's 99.99% quantile of land z, mean of the samples), used for checkpoint scoring (8 samples) and test
   prediction (32 samples, kept as members).
4. Diffusion training length: 300 epochs of the training archive (the sparse test's setting; the preliminary fixed the
   steps at 300 A3-epochs and the larger archives were still improving), EMA checkpoint scored 12 times (every 1/12 of
   the run), lowest validation RMSE kept. A3 is retrained under this design (sampler change), not reused.
5. All methods are refitted on these archives (A3 included), except day-only RK and day-only TabICL, which use no archive
   and are taken from ../sparse_test.

Pre-stated readings (as in the preliminary): complexity pays if TabICL or diffusion beats the kriging reference (upper
limit < 1) on RMSE or CRPS at A10 or A30; zero-shot works if Z1/Z2 beats day-only RK, and breaks kriging outright only if
it also beats archive SK at A3.

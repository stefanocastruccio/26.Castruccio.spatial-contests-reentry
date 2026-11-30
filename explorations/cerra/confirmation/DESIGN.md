# Confirmation test: the pilot's procedure rerun on later years (FROZEN 2026-11-29)

Status: frozen on 2026-11-29 with the owner's approval, before any CERRA field of 2020 or later was opened (the files
were downloaded beforehand and left unopened). Owner's choices: the four checks C1-C4 as written; the pilot's 24
validation days; all methods kept, TabICL with archive features included. Every later change goes under Deviations,
with its date and whether any test score had been seen. This test is separate from the submitted paper; its results
are reported whatever they show.

Purpose: the pilot (stages archive_test to ext_test) was built in stages, and some choices were made after test scores
of 2019 had been seen (its Supporting Information S5, Deviations). This test reruns the final procedure, now fixed
in full, on years nobody has looked at: everything is shifted forward by two years for training and validation, and
tested on 2021-2025.

## 1. What changes (only the years)
- Archives, contiguous and ending 2019: A3 = 2017-2019, A10 = 2010-2019, A30 = 1990-2019 (previously ending 2017).
- Zero-shot sources (Carpathians and Pyrenees windows of ../full_test/windows.json): training 1990-2019; validation =
  the source's 2020 days by the day rule.
- Validation days (Alps): the first two days of each month of 2020 with land-mean precipitation > 2 mm (previously 2018).
- Test days: all days of 2021-2025 with land-mean precipitation > 2 mm over the land cells of the Alpine crop (the
  pilot's day rule; previously the 196 days of 2019), in calendar order.
- Data of 2026 and later are never read. The 2019 test days become training data of the archives that include 2019.

## 2. What stays exactly as in ../ext_test (and, through it, ../full_test and ../scaling_test)
- Region and cells: the Alpine 74 x 117 crop, land cells (mask >= 0.5); tasks sparse2 (2%) and sparse05 (0.5%);
  the mask rule of ../ext_test (fixed seed per day and task, the day index counted within this test's day list).
- Methods, all refitted on the new archives with the same code, settings and seeds: (i) day-only regression kriging;
  (ii) archive simple kriging; (iii) EOF reconstruction; (iv) log-scale archive kriging; (v) censored-Gaussian
  archive kriging (cgsk); (vi) TabICL with archive features; (vii) TabICL with the archive kriging prediction;
  day-only TabICL; borrowed-covariance kriging (medians of maximum-likelihood fits on the source regions' days);
  (viii) diffusion A3 / A10 / A30, diffusion A30 without the input (ii), and the zero-shot diffusion models trained on
  the Carpathians and on the Pyrenees.
- Choices made on the validation days by the same rules and grids: shrinkage factors of (ii), (iv) and (v); EOF number
  and ridge penalty; diffusion checkpoint (12 checkpoints, lowest validation RMSE of the mean of 8 samples). No other
  choice is made.
- Diffusion sampler fixed, not re-chosen: DDIM with eta 1, 250 of the 1,000 steps, predicted clean field clipped at the
  99.99% quantile of the training archive's land values of z, point prediction = mean of the 32 samples.
- References chosen on the validation days by the rules of ../ext_test section 3: RMSE, the lowest of day-only RK,
  archive SK and cgsk; CRPS and Brier, the lower of log-scale SK and cgsk; zero-shot comparisons against day-only RK.

## 3. Scores (fixed)
- RMSE of the point prediction; Brier scores for exceeding 10 and 25 mm (fraction of the 32 members above).
- CRPS as in the pilot's final scoring: the fair ensemble estimator for the sample-based methods (diffusion, cgsk) and
  the quantile score over the 32 levels for the methods whose members are quantiles.
- Intervals: primary, the paired day-level bootstrap (test days resampled with replacement, method and reference on
  the same resample, 10,000 resamples, seed 0); also the pilot's block bootstrap of the design (10 k-means blocks per
  day, ratio to the reference's fixed score), for comparability. A method beats the reference if the upper 95% limit
  is below one; the reference is better if the lower limit is above one.

## 4. What counts as confirmation (fixed)
The pilot's statements and what confirms each, under the primary intervals:
- C1, history helps the predictive distribution: diffusion beats the CRPS reference with A10 and A30 at both densities.
- C2, the mean: diffusion is at most narrowly ahead of the RMSE reference; reported as observed (no direction fixed).
- C3, zero-shot: the zero-shot diffusion models have a higher RMSE than day-only RK; their CRPS relative to day-only RK
  is reported with its interval.
- C4, day-only TabICL lowers the CRPS relative to day-only RK with 2% observed.
Each is reported as confirmed, contradicted (resolved in the opposite direction) or not resolved.

## 5. Rules
- The fields of 2021-2025 are read before scoring only to (a) select the test days by the day rule and (b) extract the
  observed cells of each day under the mask rule; the withheld cells are read only by the scoring script, after every
  prediction has been written and committed. The 2020 fields are used only for validation (and, for the source
  regions, their own validation days).
- A run that fails (divergence, no finite loss) may be restarted with the next seed; any other change is a deviation.
- Nothing is added after any test score has been seen without a recorded deviation, reported separately.

## 6. Code
- The scripts are the pilot's own: those that produced the final stage's outputs in explorations/cerra/full_test (training,
  validation choices, borrowed covariance, archive methods) and explorations/cerra/ext_test (cgsk, day-only methods,
  TabICL, members, scoring with CRPS=qs, the day-level bootstrap), copied unchanged into ~/cerra-confirmation.
- Only year constants and paths may change. That diff, and a list of the scripts used for each method, are committed
  in ~/cerra-confirmation before any job runs. Any other code change is a deviation.

## 7. Compute (from the pilot's measured run times, scaled to about 1,000 test days)
- Retraining the six diffusion models, including checkpoint validation: about 20 GPU-hours (3.4-6 h for each 30-year model).
- Test predictions on 2021-2025: about 30-50 GPU-hours (about 5 h per model on an A10).
- Kriging, TabICL and the other methods: about 1,000 CPU core-hours, mostly TabICL with archive features.
- Elapsed: about 1-1.5 days with 4-6 GPUs and the CPU jobs in parallel.
- Data: precipitation 2020-2025 for the three regions is downloaded (unopened) in ~/cerra-confirmation/data on the
  cluster, outside every repository; the archives 1990-2019 are complete.

## Deviations
D1 (2026-11-29, before any job ran; no score seen). The pilot's code loads whole daily fields, test years included, in every job, and lin_ext.py writes the withheld values (truth_TASK.npy) during the prediction stage. To keep the code unchanged (section 6), section 5 is met procedurally: the truth files are made read-only and not opened by anything until every prediction is committed; no score of any kind on 2021-2025 days is computed before then (including the training stage's default predictions of 24 days of 2021, which are not scored); the wet-day rule uses the full fields, as the day rule always has.

D2 (2026-11-29, before any job ran; no score seen). Section 2 misdescribed the mask seed: the pilot's rule numbers each day by its index in the loaded period (now starting 2017-01-01), not by its position in the test-day list. The pilot's rule is used unchanged; the masks are fixed before any field is opened and do not depend on any outcome.

D3 (2026-11-29, 15:40 EST, owner's approval; no test score seen, withheld values not read). Section 5 says every prediction is written and committed before scoring. The prediction files total about 70 GB (members_*.npy about 1.8 GB each); committing them would put them in a git repository in the 100 GB home space, which they already filled once (2026-11-29, about 13:00 EST; ext_test/out now points to <GROUP_SPACE>/cerra-confirmation/ext_test_out). Instead, before the scoring script runs: every pred_*.npy and members_*.npy is made read-only, and a manifest of their SHA-256 checksums, sizes and paths (ext_test/predictions_sha256.txt) is committed; the scoring script reads only files listed there and checks each checksum before scoring. Everything else in section 5 is unchanged.

# Confirmation test: facts and where each is recorded

The pilot's final procedure (explorations/cerra/ext_test of this repository, the 196 wet days of 2019) rerun on years nobody
had looked at, under a design frozen on 2026-11-29 before any field of 2020 or later was opened (DESIGN.md). Paths are
relative to confirmation/, which mirrors the confirmation repository (git history in GITLOG.txt). Code is copied as
committed there, except that user names, host names and absolute paths are replaced by placeholders (<REPO>, <HOME>,
<CONDA_ENV>, <PAPER_REPO>, <JOB_LOG_DIR>, <GROUP_SPACE>, <HOST>); DESIGN.md differs from the frozen text only by that
substitution (one path in D3).

## Periods and days
| Fact | Value | File |
|---|---|---|
| Fields loaded for the Alps | 2017-01-01 to 2025-12-31 (2026 and later never read) | SCRIPTS.md; full_test/common_scale.py |
| Archives (training, Alps) | A3 = 2017-2019 (1,095 days), A10 = 2010-2019, A30 = 1990-2019 | DESIGN.md s.1; full_test/common_scale.py (ARCHIVES + 2017-2019 base) |
| Validation days | 24: the first two days of each month of 2020 with land-mean precipitation > 2 mm (2020-01-18 to 2020-12-03) | validation_days.txt; archive_test/common.py (pick_days) |
| Test-day rule | every day of 2021-2025 whose mean precipitation over the 7,670 land cells of the Alpine crop is > 2.0 mm, calendar order | DESIGN.md s.1; full_test/common_scale.py (split_ids, TEST_DAYS=wet2021_2025) |
| Test days | 983 (2021: 187, 2022: 174, 2023: 204, 2024: 223, 2025: 195), 2021-01-01 to 2025-12-26 | test_days.txt; ext_test/common_ext.py (assert) |
| Zero-shot sources | Carpathians and Pyrenees windows (74 x 117, full_test/windows.json); training 1990-2019, validation = the source's 2020 days by the day rule | DESIGN.md s.1; full_test/common_scale.py (source) |
| Borrowed-covariance fits | Matern fits on 48 source days of 2016-2019; medians used | full_test/out/rk_borrowed_REGION_fit.json |

## Grid, cells, tasks
| Fact | Value | File |
|---|---|---|
| Region | Alpine crop 74 x 117 = 8,658 cells, land = mask >= 0.5: 7,670 land cells | alps_grid.npz; archive_test/grid |
| Observed cells per day | sparse2: 153 (2% of 7,670), sparse05: 38 (0.5%); the rest of the land cells are withheld | sparse_test/common_sparse.py (masks) |
| Mask seed | 1000 * day index + 3 (sparse2) / 4 (sparse05); day index within the loaded period starting 2017-01-01 (D2) | sparse_test/common_sparse.py; DESIGN.md D2 |
| Grid file | lat, lon, land (as the pilot's crop), mean_rain over the 983 test days (mm/day, NaN off land), n_test_days | alps_grid.npz |

## Samples, quantiles, scores
| Fact | Value | File |
|---|---|---|
| Members | 32 per day and method: diffusion and cgsk = samples (fair CRPS); kriging, log-SK, TabICL = the 32 quantile levels (k - 0.5) / 32 (quantile-score CRPS) | ext_test/common_ext.py (Q); ext_test/crps_qs.py |
| Diffusion sampler | DDIM, eta 1, 250 of 1,000 steps, clip at the 99.99% land quantile of z, 32 samples, point = mean; validation uses 8 samples | full_test/diffusion_scale.py |
| Scores | RMSE of the point prediction; CRPS; Brier for > 10 and > 25 mm (fraction of members above) | ext_test/score_ext.py |
| PRIMARY intervals | day-level paired bootstrap: the 983 test days resampled with replacement, method and reference on the same resample, 10,000 resamples, seed 0; CRPS=qs | ext_test/out/scores_ext_days_qs.json / .txt ("days" columns) |
| Secondary intervals | the pilot's block bootstrap: 10 k-means blocks per day (9,830 per task), 10,000 resamples, seed 0, ratio to the reference's fixed score | ext_test/out/scores_ext_qs.json / .txt (CRPS=qs); ext_test/out/scores_ext.json / .txt (fair CRPS for every method, as the pilot's first table) |
| Paired block bootstrap | the same blocks, method and reference on the same resample | ext_test/out/scores_ext_days_qs.json ("paired" columns) |
| Decision rule | beats the reference if the upper 95% limit < 1; reference better if the lower limit > 1 | DESIGN.md s.3 |
| Figure 4 | fig4_confirmation.png from make_fig4_confirmation.py (panels d, e: block-bootstrap intervals from scores_ext.json, as the paper's figure) | |
| Per-cell scores for the figure | ext_test/out/fig_day/percell_sparse2.npz | ext_test/percell.py |

## Results under the primary intervals (checks of DESIGN.md s.4)
| Check | Result |
|---|---|
| C1 diffusion beats the CRPS reference (cgsk) with A10 and A30 at both densities | confirmed: 2% A10 0.903 [0.898, 0.909], A30 0.880 [0.874, 0.885]; 0.5% A10 0.976 [0.968, 0.985], A30 0.949 [0.942, 0.956] |
| C2 mean, as observed (RMSE reference = archive SK for every archive and task) | 2%: A3 1.017 [1.011, 1.023], A10 0.976 [0.970, 0.983], A30 0.957 [0.951, 0.963]; 0.5%: A3 1.032 [1.025, 1.039], A10 1.018 [1.012, 1.025], A30 0.984 [0.979, 0.988] |
| C3 zero-shot RMSE higher than day-only RK | confirmed: Pyrenees 1.063 / 1.046, Carpathians 1.134 / 1.107 (2% / 0.5%). CRPS vs day-only RK: Pyrenees 0.927 [0.918, 0.936] / 0.940 [0.929, 0.951], Carpathians 0.982 [0.969, 0.996] / 1.000 [0.983, 1.017] |
| C4 day-only TabICL lowers CRPS vs day-only RK at 2% | confirmed: 0.916 [0.910, 0.922] |

## Selections and record
| Item | File |
|---|---|
| Every validation choice with its scores (shrinkages, EOF, references, diffusion checkpoints, sampler) | SELECTIONS.md (built from full_test/out, ext_test/out, sparse_test/out) |
| Scripts and command per method, year changes | SCRIPTS.md |
| Fingerprints of the 100 prediction files, committed before scoring (D3) | ext_test/predictions_sha256.txt (commit 997fada) |
| Scoring run log (manifest check, all scoring scripts) | ext_test/out/score_all.log |
| Deviations | DESIGN.md: D1 and D2 (commit 895af2b, 2026-11-29 09:31 EST, before any job), D3 (bd08bcf, 2026-11-29 15:47 EST, owner's approval, before any score) |
| Frozen design commit | e9c9e92 (2026-11-29 09:27 EST); year/path-only code diff 4dbb13d; pilot scripts copied unchanged 6f5727d |

## Methods: none failed or dropped
All methods of DESIGN.md s.2 produced test predictions for both tasks (100 files, listed in ext_test/predictions_sha256.txt;
EOF stores only point predictions and log-SK only members). No run was restarted for divergence.

## Incidents (not recorded as deviations in DESIGN.md)
On 2026-11-29 at about 13:00 EST the 100 GB home quota filled (members files). ext_test/out was moved to group space (a
symlink kept the paths). Effects, all before any test score:
- Diffusion A30 and A30 without SK: training crashed writing to the full disk (A30: empty checkpoint; A30 nosk: log
  write). Both were retrained from scratch, unchanged code and seed 0, from 14:02 EST (logs of the failed runs:
  full_test/out/diffusion_A30*.log.quota_failed_20261129). DESIGN.md s.5 allows a restart with the next seed for
  divergence only; this restart used the same seed after an I/O failure and is listed here.
- Diffusion Carpathians: all 12 checkpoints were trained and validated and the best saved (step 188,375); the crash came
  afterwards, when writing the validation summary (left empty; not included) and its unscored default predictions. Its
  log is full_test/out/diffusion_carpathians.log.quota_failed_20261129; not retrained.
- cgsk A3 / A10 / A30 failed on the full disk and were rerun unchanged; the failed logs are in ext_test/out_home_old/.
- Jobs started before the move wrote their logs to the old folder: ext_test/out_home_old/ holds those logs; where the
  same name in ext_test/out/ is empty or shorter, the old folder has the run's log.
- manifest.py first refused to write (it looked for a file name that does not exist); the check was corrected in the
  same commit as the manifest (997fada), before scoring.

## Not included or not computed
- Predictions (pred_*, members_*, ~70 GB), withheld values (truth_*), diffusion checkpoints and raw CERRA fields.
- Validation predictions of day-only RK (sparse_test/out/pred_rk_val_*.npy).
- The per-day k-means block labels (ext_test/out/blocks_ext_sparse2.npz, _sparse05.npz, 12 MB each); score_ext.py
  recomputes them with the same KMeans call.
- Not computed: scores_ext_days.json (fair-CRPS day-level file) and posthoc_diag.json (block widths, error-correlation
  distance, lag-one autocorrelation), which score_ext_days.py writes only without CRPS=qs; qs_summary, posthoc_checks,
  posthoc_summary and cgsk_ess (the pilot's post-hoc additions); the orig24 subset. The design names none of them.
- Job scheduler output files (host names and timings); their start/end times for the incidents are summarised above.

## Differences from the pilot's final stage (explorations/cerra/ext_test/DESIGN.md)
- Years: archives end 2019 (pilot 2017); validation 2020 (pilot 2018); test 983 wet days of 2021-2025 (pilot 196 of 2019);
  sources trained to 2019 and validated on 2020 (pilot to 2017 / 2018); borrowed-covariance fit days 2016-2019 (pilot
  2014-2017); loaded period starts 2017-01-01, so mask seeds use that day numbering (D2).
- Every model and choice was refitted on the new archives (the pilot's ext_test reused the full_test fits); same code,
  grids, rules and seeds.
- Primary intervals are the day-level paired bootstrap (the pilot's stated rule was the block bootstrap; its day-level
  paired bootstrap was a post-hoc addition). The block bootstrap is reported as secondary.
- CRPS of quantile-member methods by the quantile score (CRPS=qs) from the start (a post-hoc addition in the pilot).
- Checks C1-C4 fixed in advance (DESIGN.md s.4).
- D1: section 5 met procedurally (truth files read-only, unopened until scoring); D3: SHA-256 manifest committed
  instead of the prediction files.
- Not repeated: the pilot's post-hoc diagnostics and the 24-day subset tables (see above).

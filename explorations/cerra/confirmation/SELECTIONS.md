# Selections made on the validation days (2020)

Every choice below was made on the 24 validation days of 2020 (validation_days.txt; the sources' own 2020 days for the
zero-shot models), by the pilot's rules and grids, before any test field was scored. Values are validation scores
(RMSE and CRPS in mm/day). Source files are under confirmation/ (paths relative to it).

## Archive simple kriging (ii) and EOF reconstruction (iii)
Source: full_test/out/archive_choices_ARCH.json

| archive | task | SK shrinkage | SK val RMSE | EOF K | EOF ridge | EOF val RMSE |
|---|---|---|---|---|---|---|
| A3 | sparse2 | 0.03 | 5.2719 | 400 | 1 | 5.3464 |
| A3 | sparse05 | 0.03 | 7.4225 | 50 | 10 | 7.3964 |
| A10 | sparse2 | 0.01 | 4.8437 | 400 | 1 | 4.8811 |
| A10 | sparse05 | 0.01 | 7.1531 | 200 | 1 | 7.1334 |
| A30 | sparse2 | 0.01 | 4.7325 | 400 | 1 | 4.7629 |
| A30 | sparse05 | 0.01 | 7.0147 | 200 | 1 | 6.9871 |

## Log-scale archive SK (iv): shrinkage
Source: full_test/out/logsk_choices_ARCH.json (fair CRPS used for the choice); ext_test/out/logsk_val_qs_ARCH.json (quantile-score CRPS, used by the reference rule)

| archive | task | shrinkage | val CRPS (fair) per shrinkage | val CRPS (qs) at chosen |
|---|---|---|---|---|
| A3 | sparse2 | 0.03 | 0.01: 2.1471, 0.03: 2.1090, 0.1: 2.1448, 0.3: 2.4032, 0.6: 2.7812 | 2.1765 |
| A3 | sparse05 | 0.01 | 0.01: 2.7965, 0.03: 2.7972, 0.1: 2.8354, 0.3: 3.0137, 0.6: 3.3538 | 2.8769 |
| A10 | sparse2 | 0.01 | 0.01: 1.9183, 0.03: 1.9336, 0.1: 2.0337, 0.3: 2.3355, 0.6: 2.7479 | 1.9818 |
| A10 | sparse05 | 0.01 | 0.01: 2.7124, 0.03: 2.7260, 0.1: 2.7890, 0.3: 2.9950, 0.6: 3.3597 | 2.7908 |
| A30 | sparse2 | 0.01 | 0.01: 1.8883, 0.03: 1.9144, 0.1: 2.0305, 0.3: 2.3394, 0.6: 2.7457 | 1.9509 |
| A30 | sparse05 | 0.01 | 0.01: 2.7030, 0.03: 2.7187, 0.1: 2.7850, 0.3: 2.9931, 0.6: 3.3639 | 2.7785 |

## Censored-Gaussian archive SK (v): shrinkage
Source: ext_test/out/cgsk_choices_ARCH.json

| archive | task | shrinkage | val CRPS | val RMSE | CRPS per shrinkage |
|---|---|---|---|---|---|
| A3 | sparse2 | 0.01 | 1.9673 | 5.7634 | 0.01: 1.9673, 0.03: 1.9795, 0.1: 2.0607, 0.3: 2.3296, 0.6: 2.7459 |
| A3 | sparse05 | 0.01 | 2.6491 | 7.7367 | 0.01: 2.6491, 0.03: 2.6677, 0.1: 2.7432, 0.3: 2.9849, 0.6: 3.4084 |
| A10 | sparse2 | 0.01 | 1.8650 | 5.5589 | 0.01: 1.8650, 0.03: 1.8962, 0.1: 2.0094, 0.3: 2.3113, 0.6: 2.7508 |
| A10 | sparse05 | 0.01 | 2.6436 | 7.9095 | 0.01: 2.6436, 0.03: 2.6667, 0.1: 2.7524, 0.3: 3.0066, 0.6: 3.4360 |
| A30 | sparse2 | 0.01 | 1.8411 | 5.5174 | 0.01: 1.8411, 0.03: 1.8771, 0.1: 1.9996, 0.3: 2.3103, 0.6: 2.7540 |
| A30 | sparse05 | 0.01 | 2.6413 | 7.9483 | 0.01: 2.6413, 0.03: 2.6659, 0.1: 2.7547, 0.3: 3.0133, 0.6: 3.4453 |

## References (rules of the pilot's ext_test/DESIGN.md section 3)
RMSE: lowest validation RMSE of day-only RK (sparse_test/out/rk_val_TASK.json), archive SK and cgsk. CRPS and Brier:
lower validation CRPS of log-scale SK (quantile score) and cgsk. Zero-shot comparisons: day-only RK.

| archive | task | val RMSE: RK / SK / cgsk | RMSE ref | val CRPS: logSK (qs) / cgsk | CRPS ref |
|---|---|---|---|---|---|
| A3 | sparse2 | 6.9039 / 5.2719 / 5.7634 | skarchive_A3 | 2.1765 / 1.9673 | cgsk_A3 |
| A3 | sparse05 | 9.6966 / 7.4225 / 7.7367 | skarchive_A3 | 2.8769 / 2.6491 | cgsk_A3 |
| A10 | sparse2 | 6.9039 / 4.8437 / 5.5589 | skarchive_A10 | 1.9818 / 1.8650 | cgsk_A10 |
| A10 | sparse05 | 9.6966 / 7.1531 / 7.9095 | skarchive_A10 | 2.7908 / 2.6436 | cgsk_A10 |
| A30 | sparse2 | 6.9039 / 4.7325 / 5.5174 | skarchive_A30 | 1.9509 / 1.8411 | cgsk_A30 |
| A30 | sparse05 | 9.6966 / 7.0147 / 7.9483 | skarchive_A30 | 2.7785 / 2.6413 | cgsk_A30 |

The scoring output (ext_test/out/scores_ext_days_qs.txt, header line of each archive) names the same references.

## Diffusion checkpoints (viii)
12 checkpoints (every 1/12 of the training steps, batch 16; steps per model in the first line of its log); chosen = lowest validation RMSE of the mean of 8 samples, averaged over
the two tasks (strictly lower replaces). Source: full_test/out/diffusion_TAG.log (and diffusion_TAG_val.json).

| model | chosen step | val mean RMSE | val RMSE sparse2 / sparse05 |
|---|---|---|---|
| A3 | 20,700 | 8.0520 | 7.3733 / 8.7307 |
| A10 | 62,975 | 7.9550 | 7.2297 / 8.6800 |
| A30 | 205,500 | 7.8350 | 7.1419 / 8.5275 |
| A30_nosk | 137,000 | 8.2030 | 7.2881 / 9.1178 |
| carpathians_nosk | 188,375 | 2.8890 | 2.1360 / 3.6422 |
| pyrenees_nosk | 85,625 | 3.9630 | 3.1234 / 4.8022 |

carpathians_nosk: its training log is diffusion_carpathians.log.quota_failed_20261129. All 12 checkpoints were validated
and the best one saved; the job then hit the full home quota while writing diffusion_carpathians_nosk_val.json (left empty, not
included) and its unscored default predictions. The checkpoint used is the best of the 12 (see FACTS.md, Incidents).

## Sampler (fixed, not chosen)
DDIM, eta 1, 250 of the 1,000 steps; predicted clean field clipped at the 99.99% quantile of the training archive's
land values of z; 32 samples per day, point prediction = their mean (full_test/diffusion_scale.py: DDIM, CLIPQ, NTEST_SAMPLES, AGG).

## Borrowed-covariance kriging
Matern fits on the source regions' days (full_test/out/rk_borrowed_REGION_fit.json); the medians are used.

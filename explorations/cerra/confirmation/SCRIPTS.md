# Scripts and commands per method (DESIGN.md section 6)

All scripts are the pilot's own, copied unchanged from explorations/cerra (commit 6f5727d); the next commit changes only
year constants and paths (see its diff). Jobs run from this directory with the pilot's job wrappers
(full_test/run_job.sh and run_gpu.sh, ext_test/run_job.sh and run_gpu.sh), which set PRECIP_DIR=data/links/alps_2017_2025.

Data (untracked, data/): data/links/ holds symlinks to the archives (paper repository data/cerra, read only), the
source grids, and the 2020-2025 files in data/precip_2020_2025*; data/links/alps_2017_2025 = the 108 monthly Alpine
files 2017-2025 (2017-2019 training base of A3, 2020 validation, 2021-2025 test).

Year changes: base period 2015-2019 -> 2017-2025; training base <= 2017 -> <= 2019; validation 2018 -> 2020 (day rule);
default test days pick_days(2019) -> pick_days(2021) (used only by the full_test scripts' own short test output, not
scored); ext test days all wet days of 2019 -> all wet days of 2021-2025 (TEST_DAYS=wet2021_2025); A10 extra years
2008-2014 -> 2010-2016, A30 1988-2014 -> 1990-2016; sources 1988-2018 -> 1990-2020, training <= 2019, validation 2020;
borrowed-covariance fit days 2014-2017 -> 2016-2019; the optional orig24 subset uses pick_days(2021).
To be set after test-day selection (stage S): the day count asserted in ext_test/common_ext.py (196 in the pilot).

## Stage T: training and validation choices (2020 days; sources' 2020 days)
| Method | Script and command | Output |
|---|---|---|
| (i) day-only RK, validation RMSE (reference rule) | sparse_test/rk.py val sparse2 / sparse05 (from sparse_test/, one thread, as sparse_test/run_all.sh) | sparse_test/out/rk_val_TASK.json |
| (ii) archive SK and (iii) EOF: shrinkage, EOF number, ridge | full_test/run_job.sh arch_lin.py A3 / A10 / A30 | full_test/out/archive_choices_ARCH.json |
| (iv) log-scale archive SK: shrinkage | full_test/run_job.sh members_scale.py logsk A3 / A10 / A30 | full_test/out/logsk_choices_ARCH.json |
| borrowed-covariance kriging: Matern fits | full_test/run_job.sh rk_borrowed.py fit carpathians / pyrenees | full_test/out/rk_borrowed_REGION_fit.json |
| (viii) diffusion A3, A10, A30, A30 nosk, carpathians, pyrenees: training + checkpoint choice | full_test/run_gpu.sh A3 / A10 / A30 / A30 nosk / carpathians / pyrenees | full_test/out/diffusion_TAG_ema.pt, _val.json |

## Stage S: test-day selection and observed cells
Test days = split_ids with TEST_DAYS=wet2021_2025 (land-mean > 2 mm, 2021-2025); masks = sparse_test/common_sparse.py
masks (seed 1000 * day index + 3 / 4). The count is recorded and set in the assert of ext_test/common_ext.py.

## Stage P: predictions on the test days (choices of stage T only)
| Method | Script and command |
|---|---|
| (ii) archive SK, (iii) EOF, (iv) log-scale SK members | ext_test/run_job.sh lin_ext.py A3 / A10 / A30 |
| (v) cgsk (shrinkage on the 2020 validation days, then test) | ext_test/run_job.sh cgsk.py A3 / A10 / A30 |
| (iv) log-scale SK validation CRPS (quantile score; reference rule) | ext_test/run_job.sh logsk_val_qs.py A3 / A10 / A30 |
| (i) day-only RK | ext_test/run_job.sh rk_ext.py day sparse2 / sparse05 |
| borrowed-covariance kriging | ext_test/run_job.sh rk_ext.py carpathians / pyrenees sparse2 / sparse05 |
| day-only TabICL | ext_test/run_job.sh tabicl_ext.py day A3 sparse2 / sparse05 |
| (vi) TabICL with archive features | ext_test/run_job.sh tabicl_ext.py arch A3 / A10 / A30 sparse2 / sparse05 |
| (vii) TabICL with the archive kriging prediction | ext_test/run_job.sh tabicl_ext.py archsk A3 / A10 / A30 sparse2 / sparse05 |
| (viii) diffusion, 32 samples, DDIM 250, eta 1 | ext_test/run_gpu.sh A3 / A10 / A30 / A30 nosk / carpathians / pyrenees |
All pred_* and members_* files are committed before scoring.

## Stage R: scoring (after the predictions commit)
| Score | Script |
|---|---|
| Primary: day-level paired bootstrap, CRPS = quantile score for quantile members | CRPS=qs python3 ext_test/score_ext_days.py |
| Block bootstrap of the design (comparability) | CRPS=qs python3 ext_test/score_ext.py |

Stage S done 2026-11-29 12:50 EST (17:50 UTC): 983 test days (2021: 187, 2022: 174, 2023: 204, 2024: 223, 2025: 195),
first 2021-01-01, last 2025-12-26; set in the assert of ext_test/common_ext.py (was the pilot's 196). Only the land
means of the 2021-2025 fields were read for this; no score.
Stage P started while the last four diffusion models (A30, A30 nosk, carpathians, pyrenees) were still training: the
CPU methods and the A3 and A10 diffusion predictions do not depend on them. Order otherwise unchanged; truth files are
made read-only as soon as they appear.

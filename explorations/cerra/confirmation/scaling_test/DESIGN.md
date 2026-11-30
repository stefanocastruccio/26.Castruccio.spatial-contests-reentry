# Preliminary scaling and zero-shot test (owner request 2026-11-26 21:02 EST)

Written and committed before any fit; the windows (step 0) were fixed from the land mask and orography only.
Preliminary: 2010-2014 is still downloading, so the archives below are not the 3/10/30-year contiguous archives of
`../FOLLOWUP_REGIONS.md`. The final test reruns this design on those archives once all data are in.

Owner's question: with many more replicate fields, (a) same region ("global"): does a larger Alpine archive let learned
methods beat kriging, and does complexity start to pay; (b) other region ("zero-shot kriging"): does a model trained only
on another region's archive predict the Alps better than kriging without an archive?

## Fixed from `../sparse_test` (unchanged)
Alpine 74 x 117 crop, land cells only (7,670); tasks `sparse2` (153 observed cells) and `sparse05` (38); the same 24 test
days of 2019, the same masks (same seeds), validation days of 2018 for every choice; RMSE (mm) over all withheld land
cells; block bootstrap (10 k-means blocks per test day, 10,000 resamples, central 95% interval of the RMSE ratio); a
method beats the reference only if the upper limit is below one, the reference is better if the lower limit is above one,
otherwise not separated. Predictions clipped at zero. 2020 is never read. Nothing is chosen by test score.

## Step 0: source windows (land mask and orography only; `windows.py`, `windows.json`)
Among all 74 x 117 windows inside the regional crop, those with land fraction >= Alps' (0.886) minus 0.05; the one with
the smallest Wasserstein-1 distance between its land-cell orography and the Alps'. Result: Carpathians rows 45-118,
cols 34-150 of the crop (land 1.000, W1 563 m); Pyrenees rows 0-73, cols 0-116 (land 0.854, W1 313 m).

## Part S: same region, larger archive
Alpine archives (all years before 2018; 2018 = validation, 2019 = test as before):
- A3 = 2015-2017 (the sparse test's archive); A12 = 2001-2009 + 2015-2017; A28 = 1985-2009 + 2015-2017.

Methods, each re-run per archive with nothing else changed:
- S1 simple kriging with the archive covariance (shrinkage chosen on validation as before);
- S2 EOF reconstruction (K, ridge chosen on validation as before);
- S3 TabICL with archive features, S4 TabICL with archive features + archive SK (sparse test methods 6, 7);
- S5 conditional diffusion (sparse test method 8: same network, conditioning incl. the archive SK channel, loss,
  optimiser, EMA, sampler, checkpoint rule). One change forced by the larger archive: training length is fixed in
  optimiser steps, 20,700 (= 300 epochs of A3), with the EMA checkpoint scored every 1,725 steps (= 25 A3 epochs), so
  every archive gets the same compute. For A3 this is the sparse test's run; its predictions are reused, not refitted.
References per archive, as in the sparse test: kriging = the better on validation of day-only regression kriging and
S1; global linear = the better on validation of S1 and S2 (for S3-S5).
Pre-stated reading: "more data helps" = a method's test RMSE falls from A3 to A28; "complexity pays with data" = S3, S4
or S5 beats the global linear reference at A28 (upper limit < 1).

## Part Z: zero-shot (training on another region only)
Source archives: Carpathians (primary) and Pyrenees (secondary), windows of step 0, 1985-2008 for training, the 2009 days
picked by the sparse test's day rule (first two days per month with land-mean > 2 mm) for validation, with sparse masks
drawn by the same rule on the source land cells. No Alpine precipitation is used for training or any choice.
- Z1 zero-shot diffusion: the S5 model without the archive-SK channel (it needs an Alpine archive), i.e. conditioned on
  the observed cells, the mask and elevation standardised by each region's own land mean and sd; trained on the source
  archive (20,700 steps, checkpoint on the source validation days); applied to the Alpine test days with the source
  scale for z. 
- Z2 borrowed-covariance kriging: day-only regression kriging (sparse test method 1) with the Matern range, smoothness
  and nugget fraction fixed to the median of the same ML fits on 48 source days (the first day with land-mean > 2 mm of
  each month, 2005-2008; elevation trend by OLS on all land cells, Matern fit on 2,000 random land cells); the elevation
  trend is still fitted on the Alpine day. Distances in km on each region's own local projection.
- Control Z0: the Z1 model trained on the Alpine A28 archive (2018 validation): separates the cost of the missing SK
  channel from the cost of the region change.
Reference: day-only regression kriging (sparse test method 1; no archive, as a zero-shot method has none). Also reported,
for information: TabICL on the day alone (a foundation model, already zero-shot), and S1 at A3 (kriging with a local
3-year archive).
Pre-stated reading: zero-shot kriging "works" if Z1 (or Z2) beats day-only kriging (upper limit < 1) on a task; it
"breaks kriging" outright only if it also beats S1 at A3.

## Compute
CPU (16 slots, long queue): S1-S2 per archive, S3-S4 per archive and task, Z2. GPU (one card, general GPU queue, never
the Crippa nodes): S5 for A12 and A28, Z1 for both sources, Z0.

## Deviations
1. Compute only (2026-11-26 21:50 EST, before any test prediction of Z2 or S3-S4 existed): in run_cpu.sh the Z2 source
   fits ran one day at a time on one core (about 20 min per day, 16 h for 48 days) and blocked S3-S4. Job 1825426 was
   stopped after S1-S2 had finished (their outputs kept); the rest runs as separate 16-core jobs (`run_cpu2.sh`): S3-S4;
   Z2 fits per region with the 48 fits in parallel (residuals and subsets drawn in day order first, so the fits are those
   of the sequential loop); then the Z2 predictions. Resubmitted a few minutes later with more cores (Z2 fits: 48 per region, all 48 fits at
   once; S3-S4: one 16-core job per archive and task). No method, setting or data changed.
2. Diffusion sampler (owner 2026-11-26 22:00 EST: "fix diffusion now"; written before any re-prediction of the test
   days). The first scores showed the diffusion RMSE growing with the archive, and the validation logs showed why: the
   training loss falls smoothly, but on validation days a few samples explode (up to 860 mm where the truth peaks at
   98 mm; `diag_diffusion.py`, validation days only), and the mean of the samples is dominated by them. Fix, chosen on
   validation days only (`valgrid.py`): for each of the six trained checkpoints (A3 = the sparse test's, A12, A28,
   A28 no-SK, Carpathians, Pyrenees) the validation RMSE (all validation days, both tasks, 8 samples) of 8 sampler variants:
   DDIM steps {50, 250} x x0 clip {1.2 x archive max of z (as run), the archive's 99.99% quantile of land z} x
   aggregation of the samples {mean, median}. ONE variant for all models: the lowest validation RMSE averaged over the six
   checkpoints and both tasks. The test days are then re-predicted from the stored checkpoints (no retraining; 32 samples,
   seed 1) with that variant and scored as additional rows; the original rows stay in the table.

## Addendum P: probabilistic scores (owner request 2026-11-26 22:20 EST, "try CRPS now"; written before these fits)
Exactly as ../sparse_test Addenda B and C, on the same test days, tasks, masks and withheld cells: 32 members per cell
(Gaussian/TabICL quantiles at (i - 0.5)/32, diffusion samples), clipped at zero; fair ensemble CRPS (primary) and Brier
scores at 10 and 25 mm; same block bootstrap and rule. Members for A12 and A28: archive SK (Gaussian, SK variance),
log-scale archive SK (shrinkage by validation CRPS as Addendum C), TabICL with archive features and stacked (quantiles,
same fits as S3-S4); diffusion: 32 samples per day from each stored checkpoint with the sampler of Deviation 2. A3 members
are the sparse test's (diffusion re-sampled with the Deviation 2 sampler). Z2 members: the ordinary-kriging Gaussian of
../sparse_test/members.py with the borrowed covariance parameters (sill by profile likelihood on the day).
References: Part S per archive, log-scale archive SK (the stronger kriging distribution of Addendum C; archive SK in mm
is also shown); Part Z, day-only RK (its members from the sparse test), with log-scale SK at A3 for information.
Pre-stated reading: complexity helps the distribution if TabICL or diffusion beats the kriging reference on CRPS
(upper limit < 1) at A12 or A28. Nothing is chosen by test score.
   Result of the validation grid (out/valgrid_*.json; mean validation RMSE over the six checkpoints): DDIM 250 steps,
   clip at the 99.99% quantile, mean of the samples (5.79 mm; the sampler as run: 9.19 mm). Test re-prediction rows are
   suffixed `_fix`.
   Timeline (EST, 2026-11-26; added afterwards for the record): 21:53 the first test-day scores were computed from the
   test predictions then available, including the diffusion rows, and reported; 21:58 the decision was taken to revisit
   the diffusion sampler; 21:59-22:06 diagnosis on validation days only; 22:07 this deviation was written; 22:16-22:25 the
   validation grid ran and the variant was chosen by the rule above; 22:27-22:34 the test days were re-predicted with that
   variant. The sampler variant was therefore chosen on validation days by a rule fixed beforehand, but the decision to
   revisit the sampler followed the first test-day scores.

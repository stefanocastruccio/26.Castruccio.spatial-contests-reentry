# Sparse-network test: does a five-year archive let learned methods beat kriging when observations are scarce?

Owner request 2026-11-24 (CRC session), written and committed before any fit. Companion to `../archive_test/`
, which withholds 10-20% of each day (data-rich). Here each method sees only a sparse network of cells and
predicts every other land cell: the data-scarce setting where a prior learned from replicated fields should help most.

Framing (global vs local models, as in global forecasting):
- local linear: regression kriging on the day alone (method 1);
- global linear: simple kriging with the archive covariance, EOF reconstruction (methods 2-3): pool the archive through
  its first two moments only;
- global nonlinear: U-Net trained on the archive, TabICL (methods 4-5).
Evidence that *complex* models are needed = a global nonlinear method beating the global linear reference.

## Data, days, split (identical to ../archive_test/DESIGN.md)
CERRA-Land daily precipitation (24 h ending 06 UTC), 2015-2019, Alpine crop 74 x 117, land cells only (7,670).
Archive/training 2015-2017; validation days: first two days of each month of 2018 with land-mean precipitation > 2 mm;
test days: the same rule in 2019 (24 days). Data loading and day selection are imported unchanged from
`../archive_test/common.py`. 2020 is never read.

## Tasks (masks drawn with a fixed seed per day and task, before fitting)
1. `sparse2`: 2% of the land cells observed (153 cells, mean spacing about 40 km, like a rain-gauge network), drawn
   uniformly at random; all other land cells withheld.
2. `sparse05`: 0.5% observed (38 cells, mean spacing about 80 km, a sparse synoptic network); all other land cells withheld.
Seed: 1000 x day index + 3 (sparse2) or + 4 (sparse05).

## Methods (as in ../archive_test, with only the changes forced by the sparse input)
1. Regression kriging, day only: linear trend on elevation plus a Matern GP on the residuals (variance, range,
   smoothness, nugget by maximum likelihood on all observed cells, at most 2,000; two starting values); prediction by
   kriging from the min(150, n observed) nearest observed cells.
2. Simple kriging with the archive covariance: archive mean and empirical covariance (2015-2017), shrunk toward its
   diagonal by a factor chosen on the 2018 validation days from {0.01, 0.03, 0.1, 0.3, 0.6}.
3. EOF reconstruction: K in {5, 10, 20, 50, 100, 200, 400}, ridge penalty in {0.01, 0.1, 1, 10, 100}, chosen on the
   validation days.
4. U-Net inpainting: same architecture, inputs, loss, optimiser and early stopping as ../archive_test/unet.py; trained
   on 2015-2017 with sparse masks only (each training sample is `sparse2` or `sparse05` with probability 1/2, fresh
   random draw); early stopping on the 2018 validation days of both tasks.
5. TabICL: coordinates and elevation as features, the day's observed cells as context.
All predictions clipped at zero. Choices for methods 2-4 per task on the validation days only.

## Score and decision rule (identical to ../archive_test/DESIGN.md)
- RMSE (mm) over all withheld land cells of the 24 test days, per task; MAE also reported.
- Block bootstrap: withheld cells of each test day grouped by k-means on coordinates into 10 blocks (240 per task);
  10,000 resamples of blocks with replacement; ratio = method RMSE on the resample / reference RMSE on the original
  test set; central 95% interval.
- Primary reference (kriging): the better of methods 1 and 2 on the 2018 validation days (blind). A method beats
  kriging on a task only if the upper limit is below one; kriging beats it if the lower limit is above one; otherwise
  not separated.
- Secondary reference (global linear): the better of methods 2 and 3 on the validation days. Same interval and rule
  for methods 4 and 5 against it: this is the test of whether model complexity, not just the archive, is needed.
- Nothing is chosen by test score.

## Addendum A (owner request 2026-11-24 12:00 EST; written and committed before any of these fits)
After the first results (out/scores.txt, 46033526): TabICL above saw only the day's observed cells, so it did not test
learning from the archive. Two arms that do, on the same days, tasks, masks, scores and decision rule (both references
unchanged: kriging = archive simple kriging, global linear = archive simple kriging, as chosen on validation above).

6. TabICL with archive features (`tabicl_arch`). Same as method 5, but each cell's features are: x, y, elevation, the
   archive (2015-2017) mean and standard deviation at the cell, and the cell's loadings on the 10 leading archive EOFs
   (15 features). Context: all the day's observed cells. No choices.
7. TabICL stacked on archive kriging (`tabicl_archsk`). Features of 6 plus the archive simple-kriging prediction at
   the cell (shrinkage as chosen on validation per task). At the observed (context) cells the leave-one-out
   simple-kriging prediction is used (closed form), so the feature never contains the cell's own value. No choices.
8. Conditional diffusion model trained on the archive (`diffusion`). A DDPM (cosine schedule, 1,000 steps, epsilon
   prediction) on the full 74 x 117 field in z = log(1 + mm) scaled by the archive land sd of z, padded to 80 x 120.
   Denoiser: U-Net (base 64 channels, 3 levels, sinusoidal time embedding) conditioned on 4 channels: the observed
   cells (z, zero elsewhere), the observation mask, elevation (standardised), and the archive simple-kriging
   prediction from the observed cells in z (shrinkage 0.1). Training on 2015-2017 only, each sample with a fresh
   sparse mask (`sparse2` or `sparse05` with probability 1/2); loss: mean squared error of epsilon over land cells;
   AdamW (lr 2e-4, weight decay 1e-4), batch 16, 300 epochs, EMA of the weights (0.999). Checkpoint: every 25 epochs
   the EMA model is scored on the 2018 validation days of both tasks (RMSE in mm of the mean of 8 samples, DDIM 50
   steps); the checkpoint with the lowest validation RMSE is used. Prediction: mean in mm (expm1, clipped at zero) of
   32 samples (DDIM 50 steps) per test day. During sampling the predicted clean field is clipped to
   [0, 1.2 x the archive maximum of z] (standard DDPM x0 clipping; added after a smoke test on 32 training days, before
   any real fit, because an untrained model overflowed). One GPU.
Scoring: out/scores.txt is regenerated with the three new methods added (same code path); both references are tested
for methods 6-8 as for methods 4-5.

## Addendum B: probabilistic scores (owner request 2026-11-24 13:25 EST; written before any probabilistic output)
RMSE rewards the conditional mean, which is what kriging targets; learned distributions may help elsewhere. Scored on
the same test days, tasks, masks and withheld cells, for every method that has a predictive distribution:
- Regression kriging, day only (method 1): Gaussian with the ordinary-kriging variance of a new observation (sill from
  the profile likelihood on the fitting cells, nugget included); same fits as the point predictions (same seeds).
- Simple kriging, archive covariance (2): Gaussian with the simple-kriging variance under the shrunk archive covariance.
- TabICL (5), TabICL with archive features (6), stacked (7): the model's own predictive quantiles (same fits).
- Conditional diffusion (8): 32 samples per test day from the selected checkpoint (new seed 2; the point predictions
  above are not changed).
EOF reconstruction and the U-Net have no predictive distribution and are not scored.
Each predictive distribution is represented per withheld cell by 32 members: for the Gaussian and TabICL methods the
quantiles at levels (i - 0.5)/32, i = 1..32; for diffusion its samples; all clipped at zero.
Scores per cell: CRPS (fair ensemble estimator; primary) and the Brier score for exceeding 10 mm and 25 mm (probability
= fraction of members above; secondary). Same block bootstrap and rule as for RMSE, on the ratio of the mean score to
that of the kriging reference (archive simple kriging on both tasks, as chosen on validation above). Nothing is chosen
by test score.

## Addendum C: log-scale kriging (owner request 2026-11-24 19:40 EST; written and committed before this fit)
Addendum B gave kriging a Gaussian predictive distribution in mm, a poor shape for skewed, non-negative rainfall, so
the CRPS gain of TabICL with archive features could be an artefact of that shape. One added method:
9. Log-scale (transformed-Gaussian) simple kriging with the archive covariance (`logsk`). z = log(1 + mm) on land;
   archive (2015-2017) mean and empirical covariance of z, shrunk toward the diagonal by a factor chosen per task on the
   2018 validation days from {0.01, 0.03, 0.1, 0.3, 0.6} by the mean fair CRPS in mm (same validation days and the same
   mask rule as the test days). Prediction at each withheld cell: Gaussian in z with the simple-kriging mean and
   variance; 32 members = expm1 of its quantiles at (i - 0.5)/32, clipped at zero; point prediction = mean of the members.
Scoring: CRPS and Brier scores exactly as in Addendum B. The Addendum B tables are unchanged (reference: archive simple
kriging in mm) with method 9 added; a second set of tables uses method 9 as the reference, same bootstrap and rule.
Pre-stated reading: the CRPS gain of methods 6-7 at `sparse2` counts as robust to the kriging distribution only if their
upper limit is also below one against method 9. Method 9's RMSE is reported for information only; the RMSE references
and tables are not changed. Nothing is chosen by test score.

## Deviations
1. Diffusion sampler (2026-11-24 12:25 EST, before any test prediction was used; the first diffusion job 1813858 was
   stopped and its outputs discarded). The design said "DDIM 50 steps" without the stochasticity; the first run used the
   deterministic sampler (eta 0), which diverged: on the 2018 validation days the error stayed at 15-45 mm because the
   x0 estimate of the first step (signal fraction 1e-5) was never corrected. Diagnosed on two validation days with the
   epoch-50 checkpoint: one-step denoising was accurate at every noise level, so the network was fine. Change: ancestral
   sampling (DDIM with eta 1, 50 steps); at every step the predicted clean field is set to zero off land (as in training),
   clipped to [0, 1.2 x the archive maximum of z], and epsilon recomputed from it. Everything else unchanged; the model is
   retrained from scratch with the same seed.

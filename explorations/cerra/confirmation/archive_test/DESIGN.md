# Does a five-year archive let learned methods beat kriging? (CERRA-Land precipitation)

Written 2026-11-24, before any model was fitted. Nothing below may be changed after results are seen; any later
change is recorded as a deviation at the end of this file.

## Data
- CERRA-Land daily total precipitation (mm, 24 h ending 06 UTC), 2015-2019, Alpine box 44-47.5 N, 6-14 E, 74 x 117
  grid, land cells only (land-sea mask >= 0.5; 7,670 cells). Elevation from the CERRA orography on the same grid.
- Archive: 2015-2017 (training) and 2018 (validation, used only for the blind choices below).
- Test year: 2019. 2020 is never touched (reserved for the owner's blind competition days).

## Test days (fixed rule)
For each month of 2019, the first two days in calendar order whose land-mean precipitation exceeds 2 mm (24 days if every
month has two). Validation days: the same rule applied to 2018.

## Tasks (masks drawn with a fixed seed per day, before fitting)
1. Blocks: the grid is cut into 8 x 8-cell tiles (about 44 km); tiles are drawn at random until at least 20% of the
   land cells are withheld.
2. Random cells: 10% of the land cells withheld at random.
Each method sees the rest of that day's field (all other land cells) and predicts the withheld cells.

## Methods
1. Regression kriging, day only: linear trend on elevation (least squares on the observed cells) plus a Matern GP on the
   residuals (variance, range, smoothness and nugget by maximum likelihood on up to 2,000 observed cells); prediction
   by kriging from the 150 nearest observed cells.
2. Simple kriging with the archive covariance: archive mean and empirical covariance of the 2015-2017 fields at the
   land cells, shrunk toward its diagonal by a factor chosen on the 2018 validation days; prediction by simple kriging
   from all observed cells of the day.
3. EOF reconstruction: leading K EOFs of the archive anomalies; for a test day the coefficients are fitted by ridge
   regression on the observed cells and the field is reconstructed at the withheld cells. K and the ridge penalty are
   chosen on the 2018 validation days.
4. Neural inpainting: a small U-Net trained on the 2015-2017 fields with random masks of both kinds (inputs: the
   masked field on a log(1 + x) scale, the mask, elevation; loss: squared error in mm at the masked land cells), early
   stopping on the 2018 validation days.
5. Foundation model: TabICL with coordinates and elevation as features and the day's observed cells as context (a random
   subset if the context limit is exceeded).
All predictions are clipped at zero. Choices for methods 2-4 are made per task on the validation days only.

The kriging reference for each task is the better of methods 1 and 2 on the 2018 validation days (blind).

## Score and decision rule
- RMSE (mm) over all withheld land cells of the 24 test days, per task; MAE also reported.
- Block bootstrap: the withheld cells of each test day are grouped by k-means on their coordinates into 10 blocks
  (240 blocks per task); 10,000 resamples of the blocks with replacement.
- Marginal interval, as in the paper: on each resample the method's RMSE divided by the kriging reference's RMSE on
  the original (unresampled) test set; the central 95% of these ratios.
- A method beats kriging on a task only if the upper limit of this interval is below one; kriging beats it if the lower
  limit is above one; otherwise the two are not separated.

## Deviations
1. Withdrawn. A local run had cut method 1's likelihood fit to 1,000 cells for compute time; the run was stopped
   before any result and moved to the CRC, where the design is run as written (2,000 cells, two starting values).

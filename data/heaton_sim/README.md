# Heaton et al. (2019): simulated dataset

`all_sim_temps.csv` (columns Lon, Lat, MaskTemp, TrueTemp; 150,000 pixels) is `Data/AllSimulatedTemps.RData` (object
`all.sim.data`) of the authors' public repository https://github.com/finnlindgren/heatoncomparison (commit 32a64d2,
2018-12-22; RData sha256 990d79a0b2fff68dc303c624f4eb220839eccb3091e3b4d25bc2783134c8fc92), converted without changing a value. Redistributed with credit to Heaton et al. (2019) and that
repository, which states no licence and provides its files as-is.

- Same 500 x 300 grid and the same released mask as the MODIS data (`data/heaton/all_sat_temps.csv`): 105,569 training
  pixels (MaskTemp observed, equal to TrueTemp) and 44,431 test pixels (MaskTemp missing). TrueTemp is given at every pixel.
- The field was simulated by the organisers from a Gaussian process with constant mean, exponential covariance and nugget,
  with parameters estimated on a random sample of 2,500 MODIS pixels (Heaton et al. 2019, Section 3). The teams were
  instructed to use an exponential correlation, a nugget and a constant mean.
- Values range from 33.91 to 53.80.

`leaderboard.csv`: published scores of the 12 entries on the 44,431 test pixels, from Table 2 of the journal version
(Heaton et al. 2019, JABES 24:398-425, p. 417) (checked against the published PDF). The arXiv version
(arXiv:1710.05013v3) has 13 rows: two NNGP rows (conjugate and response; the journal keeps one, with the conjugate row's numbers)
and a different predictive-process row (arXiv MAE 0.89, RMSE 1.21; journal 1.06, 1.43). All other rows are identical. As for the
MODIS table, the journal version is used.

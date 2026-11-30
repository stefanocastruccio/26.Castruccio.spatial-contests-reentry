# Data

All inputs are in `data/` (checksums in `CHECKSUMS.sha256`). Every dataset is read by `models.load(<key>)`, which is
the only place where preprocessing happens; the target column is always called `lz`, and for the competitions the
column `split` separates the released training data (`train`) from the withheld test locations (`test`). Only data
released to the original participants are used as model input. The test values are used only for scoring.

## Competitions

### SIC97: rainfall in Switzerland (`sic97`)
- Files: `data/classic/sic97_train.csv` (100 stations), `data/classic/sic97_test.csv` (367 stations); columns
  `x`, `y` (km), `altitude` (m), `rain` (1/10 mm, 8 May 1986). `altitude` is the elevation of each station read from the
  digital elevation model of Switzerland given to the SIC97 participants (main text, Section 2).
- Published scores: `data/sic97/entries.csv`: 15 entries of 1997 (`when == 1997`) whose RMSE and MAE on the 367
  stations were recovered from the papers reprinted in Dubois, Malczewski and De Cort (2003), *Mapping radioactivity in
  the environment: SIC97*, EUR 20667 (column `source` gives table or page), and 5 post-competition models of Gilardi
  and Bengio (`when == 2003`). Scores are in 1/10 mm; the paper shows mm.
- Source of the station data: the SIC97 data set (Dubois, Malczewski and De Cort 2003), redistributed here from the
  `gstat` R package (`sic97`, GPL >= 2), with credit to the organisers.
- Preprocessing: `lz = rain`; covariate `alt = altitude / 1000`.

### SIC2004: gamma dose rate in Germany (`sic2004`, `sic2004e`)
- Files: `data/sic2004/sic_val.csv` (the 200 stations released on the test day), `sic_test.csv` (808 withheld stations),
  `sic_train.csv` (the ten earlier days at the 200 stations: the optional covariate of the full-information entries, models.FULL) and `sic_grid.csv` (the prediction grid; not used). Columns `x`, `y` (m),
  `dayx` (routine day), `joker` (the same day with a simulated release; emergency scenario), nSv/h.
- Published scores: `data/sic2004/table4_results.csv`, all 31 submissions from Dubois and Galmarini (2005), Table 4
  (MAE, ME, RMSE and Pearson r for both scenarios; suffix 1 = routine, 2 = emergency; first row = emergency winner).
- Source: the SIC2004 data set (Dubois and Galmarini 2005), as distributed in the `gstat` R package (`sic2004`,
  GPL >= 2; github.com/r-spatial/gstat).
- Preprocessing: coordinates m -> km; `lz = dayx` or `joker`.

### MODIS land-surface temperature, Heaton et al. (2019) (`heaton`)
- File: `data/heaton/all_sat_temps.csv`, the 500 × 300 grid of 4 August 2016 with columns `Lon`, `Lat`, `MaskTemp` (the
  released image, missing under the cloud mask of another day) and `TrueTemp` (the full image).
- Source: `Data/AllSatelliteTemps.RData` of the comparison repository github.com/finnlindgren/heatoncomparison,
  converted to CSV and redistributed with credit to Heaton et al. (2019) and that repository (which states no licence
  and provides its files as-is). The underlying data are NASA MODIS land-surface temperatures, distributed by NASA
  without restrictions on use.
- Published scores: hard-coded from Heaton et al. (2019), Table 3, in `paper/make_tables_data.py` (`HEATON`; MAE,
  RMSE, CRPS, 95% coverage, minutes, cores).
- Preprocessing: rows with `TrueTemp` present (148,309); `split = train` where `MaskTemp` is present (105,569),
  `test` otherwise (42,740); `x`, `y` = km from (-93.6, 35.7) by an equirectangular projection; `lon`, `lat` kept for the
  location encoders. The cloud-mask inner folds (`tune.cloud_folds`) use the missing-pixel mask of `MaskTemp`.

### KAUST 2022, spatial sub-competitions 1a and 3a (`kaust1a1`, `kaust1a2`, `kaust3a1z1`, `kaust3a1z2`, `kaust3a2z1`, `kaust3a2z2`)
- Files: `data/kaust/1a_{1,2}_{train,test}.csv`, `1a-solutions.csv`, `3a_{1,2}_{train,test}.csv`, `3a-solutions.csv`;
  `description.txt` and `README.md` from the release.
- Source: KAUST Research Repository, doi:10.25781/KAUST-4ADYZ, licence **CC0**. Data generated with ExaGeoStat.
- Published scores: `leaderboard_1a.csv` and `leaderboard_3a.csv`, the team RMSEs from the supplementary material of
  Abdulah et al. (2022), Tables S2 and S10 (transcribed by hand; the supplementary material itself is not redistributed). The RMSE of the organisers'
  prediction with the true model (3a only) is in `protocol.yaml` (`true_model_rmse`), read by `paper/make_tables_si.py` and `paper/tierank.py`.
- Preprocessing: unit square scaled by 100; 1a: `lz = z` (train) and `z1`/`z2` of the solutions (test); 3a: each
  variable predicted separately, `lz = z1` or `z2`, test values from columns `z{2(k-1)+v}` of `3a-solutions.csv`.
  Sub-competition 3a-3 is excluded: its solution columns duplicate those of 3a-2.

### KAUST 2022, sub-competitions 1b and 3b (`kaust1b1`, `kaust1b2`, `kaust3b1z1f` ... `kaust3b3z2f`): Supporting Information only
- Not among the twenty-nine leaderboards: a scale check of 1a/3a at ten times the training size, default configurations
  only (`protocol.yaml`, `supplementary_leaderboards`).
- Files (same release as 1a/3a, values unchanged, named as for 1a/3a): `data/kaust/1b_{1,2}_{train,test}.csv` (900,000
  training and 100,000 test locations each; x, y, z), `1b-solutions.csv` (id, z1, z2, in test order),
  `3b_{1,2,3}_{train,test}.csv` (450,000 / 50,000; x, y, z1, z2), `3b-solutions.csv` (id, z1 ... z6 = dataset 1
  variables 1, 2, dataset 2 ..., dataset 3 ...). Too large for git (git-ignored); the release archive
  `second_kaust_competition_data.zip` is 172,209,751 bytes, sha256
  8b5b051421e571030dd4100fae6488df2f06ef93898c3540a23e0ad15255d7c4.
- Published scores: `leaderboard_1b.csv` and `leaderboard_3b.csv`, Tables S3 and S11 of the supplementary material
  (transcribed by hand). Table S3 lists the square roots of the 1b RMSEs: squared, they match the
  1b-2 RMSEs quoted in the paper's text (e.g. UOW 0.0375, TripleU 0.0403), and its MCRMSE column is then the mean RMSE.
  `leaderboard_1b.csv` therefore stores the squared values, i.e. RMSEs. The Table S11 ranks do not follow its MCRMSE
  column; as for 1a/3a, each dataset and variable is ranked on its own RMSE column. No true-model reference is published.
- Preprocessing: as for 1a/3a. 3b keeps all three datasets (no duplicated solution columns, unlike 3a). Datasets 2 and 3
  of 3b are not independent replicates: their solution columns correlate row by row (0.91, 0.96) at different locations.
- Results: summaries of the default runs in `results2/kaust1b1`, `kaust1b2`, `kaust3b1z1f` ... `kaust3b3z2f`
  (`metrics.csv`, `uq_metrics.csv`, `deepspat_failed.txt`) and the block-bootstrap intervals in
  `paper/tables/kaust_b_bootstrap.csv`. The per-location predictions are not
  distributed; `paper/make_kaust_b_bootstrap.py` recomputes the intervals from them.

### KAUST 2021 (first KAUST competition), sub-competitions 1b and 2a (`kaust21g01` ... `kaust21g16`, `kaust21ng1`, `kaust21ng2`)

`data/kaust2021/`: the sixteen Gaussian Matérn fields of 1b (`1b_G01_{train,test}.csv` ... `1b_G16_{train,test}.csv`) and the two Tukey g-and-h fields
of 2a (`2a_NG{1,2}_{train,test}.csv`), 90,000 training and 10,000 test locations each, with the true test values, and the
organisers' assessment sheet (`leaderboard_1b.csv`, `leaderboard_2a.csv`). Provenance, generating parameters, the
organisers' true-model RMSEs and checksums: [`data/kaust2021/README.md`](data/kaust2021/README.md). Licence: none is stated by
the source (KAUST Research Repository, doi:10.25781/KAUST-8VP2V); the files are redistributed with credit to the
organisers (Huang et al. 2021). The paper reports the 1b fields in `models.K1B` (all sixteen).

### Heaton et al. (2019), simulated dataset (`heatonsim`)

`data/heaton_sim/`: the simulated field of Heaton et al. (2019) on the MODIS grid with the same missing-data mask
(`all_sim_temps.csv`) and its published leaderboard (`leaderboard.csv`, journal Table 2); see
[`data/heaton_sim/README.md`](data/heaton_sim/README.md). Source and licence as for MODIS: the comparison repository of Heaton et al. (2019),
which states no licence; redistributed with credit to the authors.

### Map borders
`data/borders/CHE_naturalearth10m.json`: the Swiss border from Natural Earth (public domain), used only to draw the SIC97 map in
`paper/figs/data_maps.png`.

## Not used as model input
- `data/sic2004/sic_grid.csv` (the SIC2004 prediction grid).
- `data/kaust2021/leaderboard_2b.csv` (a space-time sub-competition, not re-entered).
- Model weights are not redistributed: `tools/get_weights.sh` downloads TabPFN v2 and SatCLIP into `data/weights/`
  (git-ignored) and checks them; TabICL, GeoCLIP and TabPFN-3.5 download their own at first use.

## Stored results (inputs to verification)

| Directory | Produced by | In git |
|---|---|---|
| `results2/<ds>/` | `run_benchmark.py` (default configurations) + `collect.py` + `uq.py` | scores; per-location predictions except MODIS, heatonsim and KAUST (downloads of release v1.0) |
| `results_tuned/<ds>/` | `tune.py` (cluster: `cluster/tune_cfg.sh`, `tune_final.sh`) | tuning records; predictions except MODIS, heatonsim and KAUST (downloads of release v1.0) |
| `results_best/<ds>/` | `MODE=blind make_best.py` + `collect.py` + `uq.py` | scores only (predictions are copies of the above) |
| `results_bestof/<ds>/` | `MODE=best make_best.py` (better of default and tuned on the test set) | scores only |
| `results_archive/` | extracts of earlier runs that the paper quotes (k-means-fold MODIS tuning, random-context foundation models), and the outputs of `tools/fold_match.py` and `tools/kaust3b_corr.py` | yes (small files) |
| `results_tuned_ctxrandom/`, `results_tuned_lr1/`, `results_tuned_lr0.1/`, `results_tuned_lr0.03/`, `results_dspilot/`, `results_alternatives/`, `results_testday/` | `tune.py` and `tools/merge_choices.py`, `tools/merge_fullinfo.py` | records of the blind choices: random-context foundation models, deepspat learning-rate scales and its pilot tuning, the alternatives not chosen, and the runs without the optional covariate |
| `results_timing/heaton/` | separate timing refits on one node type (16 CPU cores) | times of Supporting Information Figure S7 and `timing_check.csv` |
| `paper/tables/blocks/` | `paper/bootblocks_io.py` (k-means, written on first use) | the k-means blocks of the test locations used by every block bootstrap of the paper (test row indices and labels), stored so that the intervals do not depend on the scikit-learn version or hardware |
| per-day blocks of the precipitation pilot's secondary bootstrap | `explorations/cerra/confirmation/ext_test/score_ext.py` | not stored: recomputed by the scoring script with the same k-means call |
| `results2/<ds>/deepspat_failed.txt`, `deepspat_fallback.txt` (the run's `deepspat_fallback.log`, stored as text) | CRC runs of `cluster/deepspat_run.sh` | yes: per-fold learning rate used, and the failures on 1a-1, 1a-2, 3a-1 Z2, NG1, NG2, G1, G2, G4, G5, G7 and the SIC2004 emergency |

Per-location prediction files have one row per test location: `model, family, scheme, rep, fold, idx` (row of the
dataset as loaded), `obs`, `pred`, `var`, `secs` (fit and predict time of that fold) and the 19 predictive quantiles
`q05 ... q95`.

### CERRA-Land precipitation pilot (`data/cerra_pilot/`): main text Figure 4, Supporting Information Section S5
- Source: CERRA-Land daily total precipitation (Copernicus Climate Change Service, Climate Data Store,
  `reanalysis-cerra-land`, doi:10.24381/cds.a7f3cd0b), 74 x 117 crop over the Alps, land cells only (7,670), 1990-2025
  (archives to 2019, validation 2020, test 2021-2025); 2026 and later were never read. Contains modified Copernicus Climate Change Service information; neither the European
  Commission nor ECMWF is responsible for any use of it. Licence: the Licence to Use Copernicus Products (Copernicus
  Climate Change Service), which allows redistribution with this attribution. The raw daily precipitation fields are not
  redistributed. The repository holds the land-sea mask and orography of the crop
  (`explorations/cerra/confirmation/archive_test/grid/`), which come from the CERRA single-level fields
  (`reanalysis-cerra-single-levels`, doi:10.24381/cds.622a565a, same licence), and quantities derived from the precipitation: the scores of the pilot, the
  per-cell scores and, in `alps_grid.npz`, the mean precipitation of each land cell over the 983 test days of 2021-2025.
- The pilot (design, code, logs, validation choices and scores) is in `explorations/cerra/confirmation/`.
- Files, copied by `tools/cerra_pilot_inputs.py` from `explorations/cerra/confirmation/`: `scores_ext_days_qs.json`
  (scores and ratios of every method on the 983 wet test days of 2021-2025, both tasks, all archives and the zero-shot
  part, with the design's primary intervals in the `days` field: paired bootstrap of whole test days; CRPS of the
  quantile methods by the quantile score), `scores_ext.json` and `scores_ext_qs.json` (the same with the secondary
  block-bootstrap intervals, fair and quantile-score CRPS), `percell_sparse2.npz` (per-cell mean squared error and CRPS,
  task `sparse2`, archives A10 and A30), `alps_grid.npz` (latitude, longitude, land mask, mean precipitation over the
  983 test days), `alps_borders.json` (Natural Earth 10 m country borders, public domain, clipped to the crop).

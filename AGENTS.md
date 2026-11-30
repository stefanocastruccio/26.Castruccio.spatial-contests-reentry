# Guide for AI agents

This repository reproduces the paper "Re-entering Thirty Years of Spatial Prediction Contests and Designing the Next" (S. Castruccio). Read this file, then `README.md` (reproduction levels and commands), `protocol.yaml` (the
protocol) and `claims.yaml` (what the paper claims and how each number is recomputed).

## Entry points

| Task | Command | Cost | Expected result |
|---|---|---|---|
| Check that data and stored results are intact | `make checksums` | 5 s | `CHECKSUMS.sha256: all files OK` |
| Check every quantitative claim of the paper | `make verify` (`python3 verify_claims.py`) | 5 s, numpy/pandas/scipy/pyyaml | one line per claim; summary `N of M checked claims pass ...`; exit 1 if any fails |
| Inspect one claim | `python3 verify_claims.py --only <id> -v` | <1 s | quote, expression, recomputed value, source files |
| List claims | `python3 verify_claims.py --list` | <1 s | ids, files, quotes |
| Regenerate score-only tables | `make tables` | 2 s, + scikit-learn, matplotlib | `generated tables and figures identical to the committed ones` |
| Regenerate score-only figures | `make figures` | 10 s | as above |
| Regenerate prediction-based tables and figures | `make best tables-large figures-large PRED=<release dir>` | ~10 min | as above |
| Check stored scores against predictions | `make best verify-predictions PRED=<release dir>` (`make best` first: it rebuilds `results_best/*/cache`) | ~10 min | `predictions -> scores: 797 files checked, 0 problems` |
| Rerun defaults on one leaderboard | `TORCH_THREADS=1 TABPFN35=0 DEEPSPAT=0 RESULTS=results_rerun python3 run_benchmark.py sic97 [Model ...]` then `python3 tools/compare_rerun.py results_rerun sic97` | minutes on CPU for SIC97 | all predictors identical to the stored scores except the neural process, whose early stopping on SIC97 uses 10 validation points and changes by up to about 15% with the number of torch threads (DeepKriging-P matches exactly only at 1 thread); for SIC2004 refit the covariate keys `sic2004f`, `sic2004ef`, where a few predictors differ by about 0.2-0.5% and the neural process by up to about 12% |
| Tune | `python3 tune.py <key> <Model ...>` (`RESULTS=` a new directory; every configuration is scored by 5-fold CV on all training points, as in the paper) or the SGE scripts in `cluster/` | hours (small leaderboards) to cluster-weeks (MODIS, KAUST) | `<RESULTS>/<key>/tuning/*.json` and caches |

`<release dir>` is a directory (normally the repository root) where the release v1.0 download has been unpacked
(`sha256sum -c predictions_parts.sha256; cat predictions.tar.gz.part-* | tar -xzf -`): the per-location predictions on MODIS, its simulated version and the KAUST
leaderboards (checksums in `CHECKSUMS_large_predictions.sha256`).

## Leaderboards and predictors

Dataset keys (twenty-nine leaderboards):

- `sic97`, `sic2004` (routine), `sic2004e` (emergency), `heaton` (MODIS);
- `kaust1a1 kaust1a2 kaust3a1z1 kaust3a1z2 kaust3a2z1 kaust3a2z2` (second KAUST competition, 2022);
- `kaust21g01` ... `kaust21g16` (1b) and `kaust21ng1 kaust21ng2` (2a) (first KAUST competition, 2021);
- `heatonsim` (the simulated dataset of Heaton et al. 2019, same grid and gaps as MODIS).

Supporting Information only, not among the twenty-nine: `kaust1b1 kaust1b2` and `kaust3b1z1f` ... `kaust3b3z2f` (sub-competitions
1b and 3b of the second KAUST competition, default configurations only; `protocol.yaml` `supplementary_leaderboards`,
`models.KAUST_B`, `verify_claims.KB`).

Groups in `verify_claims.py`: `ALL`, `COMP` (the ten leaderboards of SIC97, SIC2004, MODIS and the second KAUST
competition), `K1` (first KAUST competition), `K1G` (its 1b fields), `KAUST` (second KAUST competition), `HS`
(heatonsim), `SIM` (the twenty-five simulated). In `models.py`: `K1B`, `K21`, `KAUST`. `verify_claims.py` does not import
`models.py`, so the 1b fields are listed in both.

Covariate variants (not leaderboards of their own): `sic97n` (SIC97 without elevation), `sic2004f`, `sic2004ef`,
`kaust3a1z1f` ... (with the optional covariate; `models.FULL`, `models.WITHOUT`).

Model keys are the class names in `models.py` (`ALL_MODELS`; display names in `models.DISPLAY`, families and search
spaces in `protocol.yaml`). `models.applies(cls, key)` and `models.EXCLUDE` say which predictor enters which leaderboard.

## Invariants of the protocol (do not break)

1. **Blind selection.** Every predictor enters with the configuration chosen by inner cross-validation on the training
   data (`tune.py`; `results_best/`, built by `MODE=blind python3 make_best.py`). Never choose a configuration, a model
   variant, a seed, a learning rate or any other setting by looking at test scores. `results_bestof/` (better of
   default and tuned on the test set) is a sensitivity analysis only and must never feed a headline number.
2. **Test data are for scoring only.** Rows with `split == "test"` must not be used in fitting, tuning, feature
   construction or variogram estimation.
3. **Every choice is blind.** Choices between variants of an entrant (with or without the optional covariate, local or
   random context for the foundation models, the learning-rate scale of deepspat) are made by inner cross-validation on
   the training data (`tools/merge_choices.py`, logged in `results_tuned/<key>/choices.json`), and the fold design by a
   rule that uses the locations only (`tools/fold_match.py`: random folds everywhere except MODIS and heatonsim,
   cloud-mask folds on these two). `protocol.yaml` records the stage at which each entrant was added
   (the paper carries no per-entrant marks). If you add an entrant or change a protocol choice,
   record it in `protocol.yaml` and make the choice blind.
4. **Equal budget.** 20 configurations per predictor (default + 19 seeded draws; 13 for the tabular foundation
   models), 5 inner folds, competition metric (MAE for SIC2004, RMSE otherwise). Do not tune one predictor more than
   another.
5. **Ranks and ties.** Rank = 1 + number of published entries strictly better than our unrounded score; ties are marked
   '=' in the tables (`paper/tierank.py`). Tie = equal at the published precision, or, where the winner scores below the
   true-model prediction (1b, 3a-2), a score below the winner's by less than the winner's distance below it (one-sided:
   a score above the winner is ranked). Ties are not wins, even at rank 1. Resolved = the marginal 95% block-bootstrap
   interval of the ratio to the winner excludes one.
6. **Failures are reported, not patched.** deepspat failed on 1a-1, 1a-2, 3a-1 Z2, NG1, NG2, G1, G2, G4, G5 and G7
   (`results2/<key>/deepspat_failed.txt`, `deepspat_fallback.txt`) and on the SIC2004 emergency; it is excluded there
   in `models.EXCLUDE`. A configuration stopped by the 20-hour cap is recorded as not completed and left out of the
   selection.
7. **Secrets.** TabPFN-3.5 needs `TABPFN_TOKEN` in the environment. Never print it or write it to a file, a job
   script, a log, a commit or a message. Use `TABPFN35=0` to run without it.

## Generated files: do not edit by hand

Main-text Table 1 (the competitions) is written by hand in `paper/main.tex`; its counts are checked by claims
(`*_split`). Main-text Table 2 is `paper/tables/methods.tex`; Figures 1-4 are `data_maps.png`, `leaderboards.png`,
`gap_distance.png` and `cerra.png`.

| File | Generator (command) | Inputs |
|---|---|---|
| `paper/tables/kaust_b.tex` (Supporting Information Table S3), `paper/figs/tuned.png` (Supporting Information Figure S6), `paper/figs/coverage.png` (Figure S8) and, through `make_tables_si.py`, `{kaust1,kaust,spaces}.tex` (Tables S1, S2, S7) | `cd paper && python3 make_tables.py ../results_best` | `results_best`, `results2`, `results_tuned` metrics; `data/` leaderboards; `paper/tables/kaust_b_bootstrap.csv`; `tune.SPACE` |
| `paper/tables/methods.tex` | `cd paper && python3 make_methods_table.py` | `protocol.yaml`, `models.EXCLUDE` |
| `paper/tables/bootstrap_rows.csv` (every column, read by `verify_claims.py`; drawn as Supporting Information Figure S5, `figs/bootstrap.png`, by `make_leaderboard_fig.py`), `bootstrap_caption.tex`, `bootstrap_99.csv` (99% limits), `bootstrap_mcse.csv`, `bootstrap_extra.csv` | `make_bootstrap.py <results_best>` | predictions |
| `paper/tables/kaust_b_bootstrap.csv` | `make_kaust_b_bootstrap.py` (needs the 1b/3b predictions, not distributed) | 1b/3b default runs |
| `paper/tables/initial.tex` (Supporting Information Table S5) (placements without the entrants added during the study) | `make_initial.py <release dir>` | `results_best`, `results_testday`, `results_archive/`, random-context caches |
| `paper/make_bootstrap_boards.py` | (helper) | the leaderboards, metrics and winners of the block bootstraps |
| `paper/tables/blocks/*.npz` (stored k-means blocks of every block bootstrap) | `paper/bootblocks_io.py`, called by `make_bootstrap.py`, `make_bootblocks_all.py`, `make_diagnostics.py`, `make_gapdist_fig.py` and `make_kaust_b_bootstrap.py`; written only if missing | test coordinates |
| `paper/tables/bootblocks_all.{tex,csv}` (Supporting Information Table S4: number of blocks and block width, every leaderboard) | `make_bootblocks_all.py <results_best>` | predictions |
| `paper/tables/bootblocks.tex` (MODIS; repository only, `paper/ADDITIONAL_RESULTS.md`) | `make_diagnostics.py <results_tuned> <results_best>` | tuning records, MODIS predictions |
| `paper/figs/data_maps.png` | `make_data_fig.py` | `data/classic/sic97_*`, `data/sic2004/`, `data/heaton/`, `data/borders/` (Natural Earth, public domain) |
| `paper/figs/uq_cost_modis.png` (Supporting Information Figure S7), `results_best/heaton/calibration.csv` (PIT, coverage, and bias and coverage over the northern gap) | `make_uq_cost_fig.py [PRED]` (with PRED it rebuilds `calibration.csv` from the predictions) | MODIS predictions, `results_timing/heaton/timing.csv` |
| `paper/figs/leaderboards.png` (main text Figure 2), `leaderboards_all.png` (Supporting Information Figure S1), `finishing.png` (Supporting Information Figure S2, with the single method entered as one team) | `make_leaderboard_fig.py ../results_best` | metrics |
| `paper/figs/rank_{sic97,sic2004,heaton,heatonsim}.png` (every published entry and our best entry per family; in the repository only, `paper/ADDITIONAL_RESULTS.md`) | `make_rank_figs.py ../results_best` | metrics; `data/sic97/entries.csv`, `data/sic2004/table4_results.csv`, `data/heaton_sim/leaderboard.csv`, `make_tables_data.py` |
| `paper/figs/cerra.png` (main text Figure 4: the precipitation pilot) and `paper/tables/cerra.tex` (Supporting Information Tables S6-S8) and `cerra_days.tex` (repository only) | `make_cerra_fig.py` | `data/cerra_pilot/` (copied by `tools/cerra_pilot_inputs.py` from `explorations/cerra/confirmation/`, the run on 2021-2025) |
| `paper/figs/{modis,sic2004e}_maps.png` (Supporting Information Figures S7 and S5) | `make_maps.py <results_best>` | predictions |
| `paper/figs/gap_distance.png`, `results_best/{heaton,heatonsim}/by_distance.csv` | `make_gapdist_fig.py <PRED>/results_best` | MODIS predictions |
| `results_best/`, `results_bestof/` | `make_best.py` + `collect.py` + `uq.py` (`make best`) | `results2`, `results_tuned` |
| `<results>/<key>/metrics.csv`, `metrics_by_rep.csv`, `uq_metrics.csv` | `RESULTS=<dir> python3 collect.py; RESULTS=<dir> python3 uq.py` | per-location caches |
| `CHECKSUMS*.sha256` | `tools/make_checksums.sh` (`make checksums-update`) | git-tracked data and stored results |

Table captions live in the generator scripts: a caption edited in `paper/tables/*.tex` is lost at the next
regeneration. Change the generator, regenerate, and commit both.

## After any change

1. `make checksums`. If you did not intend to change data or stored results, this must still pass; if you did, run
   `make checksums-update` and say why in the commit message.
2. `make verify`. A new failure means a number in the paper no longer matches the results: fix the analysis or report
   the mismatch. Do not edit `claims.yaml` to make it pass unless the manifest itself was wrong (wrong quote, wrong
   expression), and say which.
3. If you touched code that produces results: `make tables figures` (and `tables-large`, `figures-large` with predictions) and check
   `git diff paper/tables paper/figs`.
4. If you changed the paper text: `make verify` checks that every quoted sentence still exists; update the `quote` in
   `claims.yaml` when a sentence is reworded, never the `value` unless the number changed in the results.

## Optional covariates (SIC97, SIC2004, 3a)

The entrants receive the information the original participants had, as one optional covariate. On SIC97 the elevation
is in the base key `sic97` and the run without it is `sic97n` (`models.WITHOUT`). On SIC2004 (`sic2004f`, `sic2004ef`)
and 3a (`kaust3a1z1f` ...) the covariate is built in `models.py` (`FULL`, `_set_aux_ref`) from the rows of every fit,
never from rows being predicted. `tools/merge_fullinfo.py ROOT` writes the entries under the base keys: per tuned
predictor, the better inner-CV score of the runs without (kept in `results_testday/`) and with the covariate; untuned
predictors use their default run with the covariate. Then `tools/merge_choices.py ROOT` makes the remaining blind choices
(SIC97 elevation, foundation-model context, deepspat learning-rate scale; the alternatives not chosen go to
`results_alternatives/`). Both need the full caches (`ROOT` = the repository with the downloads of release v1.0 unpacked), then `make best`.

## Where the paper's numbers come from

- Scores, ranks and per cent differences from the winners: `results_best/<key>/metrics.csv` (`RMSE_mean`, `MAE_mean`;
  SIC97 in 1/10 mm) against the published scores in `data/sic97/entries.csv`, `data/sic2004/table4_results.csv`,
  `paper/make_tables_data.py` (MODIS), `data/heaton_sim/leaderboard.csv`, `data/kaust/leaderboard_*.csv` and
  `data/kaust2021/leaderboard_{1b,2a}.csv`. Helpers `S`, `rank`, `rel` in `verify_claims.py`.
- Default-configuration numbers: `results2/<key>/metrics.csv`. Better-of numbers: `results_bestof/`.
- Selected configurations, inner-CV scores, single blind submission and Spearman diagnostics:
  `results_tuned/<key>/tuning/<Model>__holdout_0_0.json` (`configs`, `scores`, `best`, `chosen`).
- Coverage and CRPS: `results_best/<key>/uq_metrics.csv` (track `native`).
- Timings: `fit_secs` in `metrics.csv` (wall-clock seconds to fit and predict) and `results_timing/heaton/timing.csv`
  (all predictors on nodes of one type, 16 CPU cores).
- Bootstrap intervals: `paper/tables/bootstrap_rows.csv` (Figure S5) and `bootblocks.tex` (10,000 resamples; Monte Carlo standard errors
  of the limits in `paper/tables/bootstrap_mcse.csv`).
- k-means-fold MODIS tuning and random-context TabICL on MODIS, used as sensitivity comparisons: `results_archive/`.
- Per-location facts on the SIC2004 emergency: `results_tuned/sic2004e/cache/*.csv` and `data/sic2004/`.

The claim ids in `claims.yaml` follow the paper's order (abstract and Sections 1-6 of the main text, then `si_*` for the
Supporting Information).

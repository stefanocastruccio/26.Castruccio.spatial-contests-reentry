# Re-entering Thirty Years of Spatial Prediction Contests and Designing the Next

This repository reproduces the paper of the same title (Stefano Castruccio, University of Notre Dame): its data, code,
results, and a check of every number it reports. The text of the paper is in `paper/main.tex` (compiled: `paper/main.pdf`), the
Supporting Information in `paper/supplement.tex` (`paper/supplement.pdf`); `make paper` rebuilds both.

The study re-enters five blind spatial prediction competitions, twenty-nine leaderboards in total, with twenty-five
methods (thirty-two predictors). It uses only the data released to the original participants and scores the predictions
on the organizers' test sets with the organizers' metrics. Each predictor's configuration is selected by cross-validation
on the training data only.

The repository is built for two kinds of readers: people, through this file and [`DATA.md`](DATA.md), and AI agents,
through [`AGENTS.md`](AGENTS.md). Both can check every quantitative statement of the paper with one command (`make verify`).

## What is compared

**Leaderboards** (sources and terms in [`DATA.md`](DATA.md)):

| Competition | Leaderboard (dataset key) | Train / test | Metric | Published entries |
|---|---|---|---|---|
| SIC97 (1997), Swiss rainfall | SIC97 (`sic97`) | 100 / 367 | RMSE | 15 recovered |
| SIC2004 (2004), German gamma dose rate | routine (`sic2004`), emergency (`sic2004e`) | 200 / 808 | MAE | 31 |
| Heaton et al. (2019), MODIS land-surface temperature | MODIS (`heaton`) | 105,569 / 42,740 | RMSE | 12 |
| Heaton et al. (2019), simulated dataset | MODIS simulated (`heatonsim`) | 105,569 / 44,431 | RMSE | 12 |
| First KAUST competition (2021), 1b | sixteen Gaussian fields (`kaust21g01` ... `kaust21g16`) | 90,000 / 10,000 | RMSE | 31 submissions |
| First KAUST competition (2021), 2a | NG1, NG2 (`kaust21ng1`, `kaust21ng2`) | 90,000 / 10,000 | RMSE | 23 submissions |
| Second KAUST competition (2022), 1a | 1a-1 (`kaust1a1`), 1a-2 (`kaust1a2`) | 90,000 / 10,000 | RMSE | 11 teams |
| Second KAUST competition (2022), 3a | 3a-1 Z1/Z2 (`kaust3a1z1`, `kaust3a1z2`), 3a-2 Z1/Z2 (`kaust3a2z1`, `kaust3a2z2`) | 45,000 / 5,000 | RMSE | 6 teams |

**Predictors** (class names in `models.py`; full list, search spaces and the order in which they were added in
[`protocol.yaml`](protocol.yaml)):

| Family | Predictors |
|---|---|
| Baselines | IDW, linear trend |
| Kriging and Gaussian processes | ordinary kriging, regression kriging, kriging with external drift (KED), Gaussian process (anisotropic Matérn), Vecchia GP, deep compositional GP (deepspat) |
| Tree-based | random forest, RFsp, RF + residual kriging, gradient boosting (LightGBM) |
| Neural networks | NN, NN-cov, Trend + NN, DeepKriging, DeepKriging-cov, Trend + DeepKriging (coarser basis), DeepKriging-P, DeepKriging-P-cov, Trend + DeepKriging-P (the authors' specification), NN-GLS, neural process |
| Generative | conditional diffusion, conditional flow matching |
| Graph neural networks | GCN, GCN with masked labels (GCN-L) |
| Foundation models | TabPFN v2, TabICL v2, TabPFN-3.5, GeoCLIP + NN, SatCLIP + NN (MODIS only) |

Where the original participants had extra information (station elevation on SIC97, ten earlier days on SIC2004, the other
variable of each KAUST 3a pair), every predictor may use it as one optional covariate; inner cross-validation decides.

## Repository map

| Path | Content |
|---|---|
| `models.py` | All predictors (`ALL_MODELS`), data loaders (`load`), which predictors apply to which leaderboard (`EXCLUDE`, `applies`) |
| `run_benchmark.py` | Default-configuration runs on the competition split; one cached CSV per fit in `$RESULTS/<key>/cache/` |
| `tune.py` | Equal-budget tuning (20 configurations, 13 for the tabular foundation models; 5-fold inner cross-validation on the training data); search spaces `SPACE`; cloud-mask folds on MODIS |
| `make_best.py` | Builds `results_best/` (`MODE=blind`, the primary analysis) or `results_bestof/` (better of default and tuned on the test set, a sensitivity analysis only) |
| `collect.py`, `uq.py` | Aggregate the cached predictions into `metrics.csv` and `uq_metrics.csv` (RMSE, MAE, coverage, CRPS from 19 quantiles) |
| `tools/` | `merge_fullinfo.py` and `merge_choices.py` (the blind choices: optional covariate, foundation-model context, deepspat learning rate), `fold_match.py`, `compare_rerun.py`, `make_checksums.sh`, `pack_predictions.sh`, `get_weights.sh`, `cerra_pilot_inputs.py` (the inputs of Figure 4 in `data/cerra_pilot/`), `kaust3b_corr.py`, `check_refs.py` (`make check-refs`), `build_pdfs.sh` (`make paper`) |
| `cluster/` | SGE job scripts for the tuning, the full-information runs, deepspat (R wrapper `deepspat_fit.R`) and the GPU graph networks ([`cluster/README.md`](cluster/README.md)) |
| `arxiv/` | The arXiv version: the main text in a single-spaced reading layout followed by the Supporting Information, with the figures, tables, class file and bibliography it needs (`make arxiv` rebuilds it) |
| `paper/` | Text of the manuscript and Supporting Information (the sentences `claims.yaml` quotes), and the `make_*.py` scripts that generate every table in `paper/tables/` and figure in `paper/figs/` |
| `results2/` | Default configurations: scores and per-location predictions (`cache/`; on MODIS and KAUST, in the downloads of release v1.0) |
| `results_tuned/` | Tuned configurations: tuning records `tuning/<Model>__holdout_0_0.json` (every configuration and its inner-CV score) and predictions |
| `results_best/`, `results_bestof/` | Scores of the primary (blind) and sensitivity entries; `choice.csv` records default versus tuned per predictor |
| `results_tuned_ctxrandom/`, `results_tuned_lr1/`, `results_tuned_lr0.1/`, `results_tuned_lr0.03/`, `results_dspilot/`, `results_alternatives/`, `results_testday/` | Records of the blind choices: random-context foundation models, deepspat learning rates and tuning, the alternatives not chosen, and the runs without the optional covariate |
| `results_timing/` | Computing times on MODIS, all predictors on nodes of one type (16 CPU cores; host names replaced by node ids) |
| `results_archive/` | Small files the paper quotes: two extracts of earlier runs (k-means-fold MODIS tuning; random-context foundation models), the fold-matching distances (`tools/fold_match.py`) and the KAUST2 3b solution correlations (`tools/kaust3b_corr.py`) |
| `data/` | Input data and the published leaderboards ([`DATA.md`](DATA.md)) |
| `explorations/cerra/` | The precipitation pilot competition of Section 5 and Supporting Information Section S5: design documents, code and scores of each stage ([`explorations/cerra/README.md`](explorations/cerra/README.md)) |
| `claims.yaml`, `verify_claims.py` | Every quantitative claim of the paper, with the expression that recomputes it, and the script that checks them (some claims read outputs computed from the per-location predictions: the bootstrap intervals of Figure S5, the block sensitivity of Tables S4 and S5, the placements of Table S6 and the MODIS distance and calibration CSV files; at L0 they are checked against these committed files, which only the release predictions can regenerate) |
| `protocol.yaml` | Machine-readable protocol: predictors, search spaces, inner cross-validation, selection, scoring, bootstrap, tie and resolution rules |
| `CHECKSUMS.sha256`, `CHECKSUMS_large_predictions.sha256` | SHA-256 of the data and stored results in the repository, and of the large predictions in the downloads of release v1.0 |
| `requirements.txt`, `environment/` | Pinned direct dependencies; full CPU environment (`pip_freeze_cpu.txt`) and the deepspat setup (R, TensorFlow; `deepspat.txt`) |
| `Makefile` | `verify`, `verify-predictions`, `checksums`, `checksums-update`, `tables`, `tables-large`, `figures`, `figures-large`, `best`, `compare-best` (after `make best PRED=<dir>`: compares the rebuilt summaries in `<dir>` with the committed ones) |

The per-location predictions on MODIS, its simulated version and the KAUST leaderboards (1,735 files, about 4.3 GB
unpacked) are too large for git. Release v1.0 on the repository page (Releases, v1.0) has two downloads:
`predictions.tar.gz.part-00` (1,264,507,491 bytes; made by `tools/pack_predictions.sh`) and `predictions_parts.sha256`
(its checksum). After unpacking, every file is checked against `CHECKSUMS_large_predictions.sha256` in this repository.
Pretrained model weights are not redistributed: `bash tools/get_weights.sh` downloads the two that the code reads from
`data/weights/` (TabPFN v2, SatCLIP) and checks them; TabICL, GeoCLIP and TabPFN-3.5 download theirs at first use.

## Reproduction levels

All commands run from the repository root. Python 3.12 (the paper's runs used 3.12.16; `requirements.txt` pins the direct dependencies, `environment/` records the full environments).

### L0: check every claim of the paper from the stored scores (seconds)

```bash
pip install numpy pandas scipy pyyaml   # or, pinned: pip install -r requirements.txt
make checksums    # data and stored results unchanged
make verify       # python3 verify_claims.py
make check-refs   # figure and table numbers cited next to a file name in the documentation and scripts, the
                  # Supporting Information sections cited in the paper, and the paths named in the Markdown files
```

Expected output: one line per claim and the summary `N of N checked claims pass, 0 fail; M text-only claims not
checked`, with N the number of checked claims in `claims.yaml`; the exit code is nonzero if any claim fails. `python3 verify_claims.py --only <id> -v` shows the quoted sentence, the
expression, the recomputed value and the source files of one claim. The text-only claims (marked NOT CHECKED) rest on
analyses of the per-location predictions that no script in the repository recomputes; `claims.yaml` describes each.

### L1: regenerate the tables and figures (minutes)

```bash
pip install scikit-learn matplotlib pyproj
make tables       # tables that need only stored scores; reports any difference from the committed files
make figures      # Figures S1, S2 and S5, the rank figures of paper/ADDITIONAL_RESULTS.md, the main-text leaderboard, data and pilot figures (Figures 1, 2 and 4) and Tables S6-S8, from the stored scores
```

The tables and figures that need per-location predictions require the release v1.0 downloads. Put both files in the
repository root and unpack there (this adds the MODIS and KAUST caches to `results2/`, `results_tuned/` and
`results_tuned_ctxrandom/`), then

```bash
sha256sum -c predictions_parts.sha256
cat predictions.tar.gz.part-* | tar -xzf -
sha256sum -c --quiet CHECKSUMS_large_predictions.sha256
make best                       # rebuild results_best and results_bestof with their predictions (about 10 minutes)
make checksums                  # the rebuilt scores must equal the committed ones
make tables-large figures-large  # bootstrap and initial-placement outputs (Tables S4 and S5, paper/tables/bootblocks.tex and the data of Figure S5); MODIS and SIC2004 emergency maps, distance and calibration figures
make figures                    # redraws Figure S5 from the regenerated bootstrap data
make verify-predictions         # recompute every stored score from the predictions (after make best)
```

Expected output: `CHECKSUMS.sha256: all files OK` after `make best` (the scores rebuilt from the predictions are the
committed ones), `generated tables and figures identical to the committed ones` and
`predictions -> scores: 797 files checked, 0 problems`. `make best` must come first: the selected entries' predictions
(`results_best/*/cache`) are not stored in git; it copies them from `results2/` and `results_tuned/`. If the downloads are unpacked
elsewhere, run the targets with `PRED=<that directory>` and use `make compare-best PRED=<that directory>` instead of
`make checksums` after `make best`: the rebuild then writes into `<that directory>`.

### L2: refit the default configurations on one leaderboard (minutes to hours)

```bash
pip install -r requirements.txt
bash tools/get_weights.sh      # TabPFN v2 and SatCLIP weights, checked against the study's copies (TabPFN can also fetch its own)
RESULTS=results_rerun NJOBS=4 TABPFN35=0 DEEPSPAT=0 python3 run_benchmark.py sic97     # every applicable predictor
python3 tools/compare_rerun.py results_rerun sic97                            # stored versus refitted, per predictor
```

On SIC2004 the entries use the optional covariate (the ten earlier days), so refit and compare the covariate version:
`run_benchmark.py sic2004f` and `tools/compare_rerun.py results_rerun sic2004f` (the routine day; `sic2004ef` for the
emergency). The runs without the covariate are stored in `results_testday/`. On SIC2004 the refit does not match the stored scores as closely as on
SIC97: most predictors reproduce them exactly, a few differ by about 0.2-0.5%, the neural process by up to
about 12% (it is sensitive to threads and library versions; see below).

`RESULTS` must be a new directory: the runner skips every fit already cached. SIC97 and SIC2004 take minutes for all
predictors on 4 CPU threads; MODIS and each KAUST field take hours, and some predictors there were run on 16 cores or a
GPU. In a fresh refit of SIC97, 27 of the 28 predictors run here reproduced the stored scores exactly; the exception is
the neural process, whose early stopping on 10 validation points makes it sensitive to the number of threads (within
about 15%). No thread setting we tried reproduces the stored SIC97 score exactly, so that entry is reproducible only
approximately; it is also the single submission of the one-team comparison on SIC97 (Supporting Information Section S2). In general, networks, generative and foundation models can vary with hardware, threads and library versions. `TABPFN35=0` leaves TabPFN-3.5 out when no
licence token is available, and `DEEPSPAT=0` leaves out deepspat, which needs R with `deepspat` 0.3.5 and TensorFlow
(`cluster/deepspat_fit.R`).

### L3: full tuning on a cluster (days)

Tuning scores each configuration by 5-fold inner cross-validation on all training points, one configuration per job.
The SGE scripts in `cluster/` were used on the Notre Dame Center for Research Computing; see
[`cluster/README.md`](cluster/README.md) to adapt them. The small leaderboards can be tuned on a workstation:
`RESULTS=results_rerun_tuned python3 tune.py sic97 <Model ...>` (hours for all predictors; `RESULTS` must be a new
directory, since the committed tuning records are skipped and would otherwise be overwritten). The study comprises 797 tuning records and 14,742
configurations on the twenty-nine leaderboards (997 and 18,462 including the covariate variants).

## Licences

- **Code** in this repository: MIT ([`LICENSE`](LICENSE)).
- **Results and generated tables and figures** (`results*/`, `paper/tables/`, `paper/figs/`): CC BY 4.0
  ([`LICENSE-results`](LICENSE-results)), except the predictions of TabPFN-3.5 (files `TabPFN35__*`), which are
  outputs of a model licensed for non-commercial use only and are shared under the Prior Labs TABPFN-3.5 License v1.0.
- **Data**: each dataset keeps its original terms ([`DATA.md`](DATA.md)).
- **Third-party models**: TabPFN v2 (Prior Labs License 1.1; this work is Built with TabPFN), TabPFN-3.5 (Prior Labs TABPFN-3.5 License v1.0,
  non-commercial use; its weights are not redistributed: accept the licence at Prior Labs and set `TABPFN_TOKEN` in the
  environment, never in a file, or run with `TABPFN35=0`), TabICL (BSD-3-Clause), SatCLIP (MIT, vendored in
  `third_party/satclip` with its licence), GeoCLIP (from its PyPI package), deepspat 0.3.5 (R package, used unmodified).

## Citation

Castruccio, S. (2026). Same competitions, more models: re-entering thirty years of spatial prediction contests.
Manuscript.

# Record of the cluster runs

These are the scripts that actually ran the tuning on the Notre Dame Center for Research Computing (SGE), kept as a
record so that every stored tuning result can be traced to the command that produced it. Paths are replaced by the
repository's settings (`GEO_REPO`, `GEO_ENV`, `GEO_TFENV`, `GEO_TFENV_GPU`, `R_LIBS_USER`, `$HOME`); otherwise the scripts are
as run. Some were run from separate working copies of the code, noted below; the code that ran is the code in this
repository. To rerun on another cluster, start from `cluster/README.md` and the scripts in `cluster/`; these are not
meant to run unchanged elsewhere (queue names, the job-count wrapper and the watcher are specific to that cluster).
`$HOME/geo_setup` was the working directory on the cluster. `LARGE=1000000000` in older submit lines selected full-data 5-fold tuning, which `tune.py` now always does.

## Which scripts tuned which predictors

Every tuning runs `cluster/tune_cfg.sh` (twenty configuration tasks) and then `cluster/tune_final.sh` (selection and refit).
`submit/qsub_cap_qsub` is the `qsub` wrapper used for nearly every submission; it only limits the number of queued jobs and
their placement.

| Predictors | Leaderboards | Script |
|---|---|---|
| The initial entrants (IDW, linear trend, kriging, GP, random forest, RFsp, RF + kriging, the networks, DeepKriging-P, the generative models, GeoCLIP, SatCLIP, TabPFN, TabICL) | MODIS, 1a, 3a | `cluster/submit_tuning.sh` |
| Gradient boosting, NN-GLS, the neural process | SIC97, SIC2004, MODIS, 1a, 3a | `submit/submit_new_models.sh` |
| Vecchia GP; local context for TabPFN and TabICL; MODIS re-tuning on the cloud-mask folds; TabPFN-3.5 (GPU) | as listed in the script | `submit/submit_round2.sh` |
| Every applicable predictor, with the optional covariate | SIC2004 (`sic2004f`, `sic2004ef`), 3a (`kaust3a*f`), SIC97 without elevation (`sic97n`) | `cluster/submit_fullinfo.sh`, queued by `submit/submit_fullinfo_queue*.sh` |
| Every applicable predictor, plus the blind choices (random context, deepspat learning rate) | NG1, NG2, G3, G8, G11, G16 | `cluster/submit_fullinfo.sh`, `cluster/submit_blindchoices.sh`, via `submit/submit_fullinfo_queue4.sh`, `submit_fullinfo_queue5.sh` |
| The same | the other twelve 1b fields | `submit/k21b_submit.sh`, `k21b_submit_resume.sh` (restart), `k21b_fast.sh` (fast predictors first); run from a working copy with these fields added to `models.K21` |
| The same | simulated MODIS | `submit/submit_heatonsim.sh`, via `submit_heatonsim_queue.sh` |
| The three coarser DeepKriging versions | the keys in `submit/dk_tune_list.txt`, then simulated MODIS (`dk_tune_list_heatonsim.txt`) | `submit/submit_dk_tune.sh` |
| GCN, GCN-L (GPU pool, one task per GPU) | MODIS, simulated MODIS, the KAUST fields | `submit/gcn_run_gpu_job.sh` + `gcn_run_worker.sh`; the twelve later 1b fields with `gcn_k21b_*`; see also `cluster/gcn_gpu/` |
| NN, NN-cov, NN with trend, flow matching, diffusion, with elevation (re-tuned on the current search space, replacing records made with an earlier one) | SIC97 | `cluster/tune_cfg.sh` + `cluster/tune_final.sh` as in `cluster/submit_fullinfo.sh` (16 slots), through `submit/qsub_cap_qsub` |
| deepspat, learning-rate scale (blind choice) | SIC97, SIC2004 (x1, x0.1); MODIS and KAUST (x0.1, x0.03) | `cluster/submit_blindchoices.sh`, except MODIS x0.1 and 3a-2 Z1 x0.03, run one inner fold per GPU job (`cap/deepspat_lr_fold.sh`, `deepspat_lr_fold.py`) and assembled into the tuning record by `cap/deepspat_lr_assemble.py` (a reconstruction of the original inline step that reproduces both stored records byte for byte) |
| deepspat, full tuning (architecture x basis size x neighbors x steps) | the 23 keys in `results_dspilot/` | `deepspat/` (`dspilot.sh`, `ds_run_*`, `ds_big_*`, `ds_k21b_*`) |

Five GeoCLIP configurations on MODIS (0, 1, 2, 7 and 12) first failed on a corrupted read of the shared embedding cache,
written by one task while others read it. They were rerun one at a time with the same code and settings
(`cluster/tune_cfg.sh`, then `tune_final.sh` into a separate directory); the scores were filled into
`results_tuned/heaton/tuning/GeoCLIPOnly__holdout_0_0.json` (field `rerun`), and the selected configuration is unchanged.

## The 20-hour cap per configuration

A configuration still running after 20 hours is recorded in its tuning record as
`[Infinity, "not completed: configuration i stopped ... 20-hour cap ..."]` and left out of the selection.

| Jobs | Mechanism | File |
|---|---|---|
| CPU tuning arrays (`tc_*`, every `tune.py` predictor; TabPFN-3.5 on GPU) | a watcher looping every 10 minutes: for a task running 20 hours or more it writes the record and stops the task (`qdel`); the arrays themselves allow 168 hours, so the watcher is the cap | `cap/cap20.sh` (earlier version `cap20_before_20261120.sh`) |
| GCN and GCN-L GPU pools | `timeout 20h`; on exit code 124 the worker writes the record | `submit/gcn_run_worker.sh`, `submit/gcn_k21b_worker.sh`, `cluster/gcn_gpu/driver/worker.sh` |
| deepspat GPU pools | `timeout 20h`, as above | `deepspat/ds_run_worker.sh`, `ds_big_worker.sh` |
| deepspat CPU arrays | run-time limit `-l h_rt=20:00:00`; the final job writes the record for every configuration a killed task left without one | `deepspat/*.sh` (the limit is visible in `ds_k21b_submit_when_lr.sh`) |
| deepspat learning-rate folds | `timeout 20h` | `cap/deepspat_lr_fold.sh` |

Caveats, for completeness:
- The rule was introduced during the study (Supporting Information, Section S2). Applied retrospectively to the earlier
  runs, it changes no selection.
- The watcher acts only while it runs: the first two configurations it capped had run 25 and 26 hours, and during outages
  of the login node some tasks ran up to 48 minutes past 20 hours before being stopped.
- Before the rule, one configuration (MODIS, DeepKriging-P, configuration 18) was stopped by hand after 49 hours and
  recorded in the same way.
- The scripts and stored records were cleaned for publication: host names, account paths and internal notes were
  removed, also from the not-completed messages that the cap mechanisms wrote into the tuning records (the scores and
  the configurations are unchanged).
- `cap/deepspat_lr_fold.py` reads `tune.LARGE`, a setting `tune.py` had then (`LARGE=1000000000`: no subsample) and has
  since dropped; with the current `tune.py`, replace it by the number of training points.
- The tuning records written by earlier versions of `tune.py` (most of SIC97 and SIC2004 in `results_tuned`,
  `results_testday` and `results_alternatives`) have no `inner_folds` or `tune_n` field; they were made with the same 5
  inner folds on all training points. In four of them (`results_testday/results_tuned/{sic2004,sic2004e}`, coarser
  DeepKriging-P and Trend + DeepKriging-P) the configurations do not match those the current `tune.configs` draws (they were
  made with an earlier version of `tune.py`); they are kept as run.
- For the first deepspat CPU arrays the exact `qsub` lines were not kept; the scripts state the 20-hour limit, and the
  longest completed deepspat configuration in the task logs took 19 hours 44 minutes.

## Records without a script in this repository

- `results_timing/heaton/timing.csv`, `timing_check.csv` (Supporting Information Figure S7): one refit of each predictor's selected
  configuration on all MODIS training pixels, as separate cluster jobs on nodes of one type (16 CPU cores); the job scripts
  were not kept. `timing_check.csv` compares each refit's test RMSE with the stored entry.
- `results_timing/compute_totals.csv` (Supporting Information Section S4): core-hours and GPU-hours reconstructed from the
  cluster's job logs (wall-clock time of each job times the slots its script requested), since the scheduler's accounting
  was not available to users; the logs are not distributed.
- KAUST2 1b and 3b (`results2/kaust1b*`, `kaust3b*f`; Supporting Information only): default runs with `cluster/default_run.sh`
  (graph networks and TabPFN-3.5 on a GPU, DeepKriging-P with `dkp_member.sh` and `dkp_final.sh`, as on KAUST2 1a/3a), on
  the data files of the organizers' release renamed as described in DATA.md.
- `make_best.py` (`DKP_MEMBER_MIN`) replaces the time of DeepKriging-P default runs on the large datasets by the summed
  training time of its five member jobs, measured from their logs; with the stored predictions it changes nothing, because
  the stored times already include it.
- The claim marked NOT CHECKED in `claims.yaml` (the bootstrap seeds and partitions on MODIS) was computed from the
  predictions in the release with a one-off script that is not included; `claims.yaml` describes the computation. The
  99% interval on 3a-1 $Z_1$ and the bias and coverage in the northern MODIS gap, once computed the same way, are now
  written by `paper/make_bootstrap.py` (`paper/tables/bootstrap_99.csv`) and `paper/make_uq_cost_fig.py`
  (`results_best/heaton/calibration.csv`) and checked by their claims.

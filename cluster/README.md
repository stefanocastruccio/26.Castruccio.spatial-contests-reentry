# Cluster scripts (SGE)

The tuning, the full-information runs, deepspat and the GPU graph networks were run on the Notre Dame Center for Research
Computing with these Sun Grid Engine scripts. To use them elsewhere:

1. Set `GEO_REPO` (path of this repository) and `GEO_ENV` (conda environment with `requirements.txt`); `common.sh`,
   sourced by every job, reads them. deepspat also uses `GEO_TFENV`/`GEO_TFENV_GPU` (Python environments with the
   TensorFlow versions deepspat 0.3.5 needs; `environment/deepspat.txt`), `R_LIBS_USER` and, where reticulate needs it,
   `GEO_PYLIB` (the libpython those environments were built with).
2. Adapt the `#$` lines (queue names such as `long@@crc_d32cepyc`, slots, run-time limits) to your cluster.
3. Create `cluster_logs/` in the repository (job output goes there).

| Script | Use |
|---|---|
| `submit_tuning.sh [key ...]` | equal-budget tuning: one 20-task array per (leaderboard, predictor) (`tune_cfg.sh`), then one job that selects and refits (`tune_final.sh`) |
| `submit_fullinfo.sh` | the same for the leaderboards with the optional covariate (`models.FULL`: `sic2004f`, `kaust3a1z1f`, ...) |
| `submit_blindchoices.sh` | the blind choices: random-context foundation models and the deepspat learning-rate scale |
| `default_run.sh` | default-configuration runs of some predictors on one leaderboard |
| `dkp_member.sh`, `dkp_final.sh` | DeepKriging-P on the large leaderboards: five ensemble members as separate jobs, then prediction |
| `deepspat_run.sh`, `deepspat_tune.sh`, `deepspat_fit.R` | deepspat default runs and tuning (R) |
| `gcn_gpu/` | GPU pool for the graph networks ([`gcn_gpu/README.md`](gcn_gpu/README.md)) |
| `record/` | the scripts that actually ran each part of the tuning, and how the 20-hour cap was applied ([`record/README.md`](record/README.md)) |

Each configuration is stopped after 20 hours on 16 cores (`tune_cfg.sh` applies the limit); a stopped configuration is
recorded as not completed and left out of the selection (Supporting Information Section S2). In the study the limit was
applied by a watcher and by `timeout` in the GPU pools: see `record/README.md`.

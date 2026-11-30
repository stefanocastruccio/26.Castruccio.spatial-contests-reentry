# Graph networks on GPUs (GCN, GCN-L)

The graph networks were fitted on GPUs on MODIS, its simulated version and the KAUST leaderboards; their stored results
are in `results2/` (default configuration) and `results_tuned/` (tuned) like every other predictor. The GPU code is the last
section of `models.py`: when `torch.cuda.is_available()`, `GCN.fit`, `GCN._inputs` and `GCN.predict` place the graph,
features, labels and networks on the GPU; otherwise they fall back to the CPU code. The algorithm, seeds and early
stopping are the same in both cases; only the masked-label draws of GCN-L come from the CUDA random generator.

| file | what |
|---|---|
| `driver/tasks.txt` | the task lines run: `cfg <key> <model> <i>` (one tuning configuration), `final <key> <model>` (select and refit), `default <key> <model>` (default configuration) |
| `driver/worker.sh` | pool worker: claims task lines (atomic `mkdir`), runs up to `n` at a time on its GPU, applies the 20-hour cap per configuration |
| `driver/gpu_job.sh` | SGE job: 1 GPU, 4 slots, runs `worker.sh 3` |
| `environment.txt`, `pip_freeze.txt` | Python, torch and CUDA versions of the environment used |

To rerun: set `GEO_REPO` and `GEO_ENV` (see `../common.sh`) and `GEO_RUN` (a working folder for claims, logs and status;
default `~/gcn_run`), copy `tasks.txt` and `worker.sh` there, create its subfolders `claims/`, `logs/` and `status/`, and submit `gpu_job.sh` from `GEO_RUN` once per GPU (its job output goes to `GEO_RUN/logs`). Tuned runs write to `results_gcn/` and
default runs to `results_gcn_default/`; move them into `results_tuned/` and `results2/` and run `tools/merge_choices.py`
as for the other predictors (AGENTS.md, "Optional covariates", and `make best`).

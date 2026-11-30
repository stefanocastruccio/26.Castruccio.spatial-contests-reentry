#!/bin/bash
#$ -q long@@crc_d32cepyc,long@@acms_d32cepyc
#$ -pe smp 16
#$ -l h_rt=96:00:00
#$ -cwd
#$ -j y
#$ -o cluster_logs
# DeepSpat (deepspat_nn_GP through cluster/deepspat_fit.R) on one dataset, all outer folds, cached per fold in $RESULTS.
#   CPU: qsub -N ds_<ds> cluster/deepspat_run.sh <dataset> DeepSpat
#   GPU: qsub -N ds_<ds> -q gpu -l gpu_card=1 -pe smp 4 -v DS_GPU=1 cluster/deepspat_run.sh <dataset> DeepSpat
# Learning-rate scale: chosen per leaderboard by inner cross-validation (x1 or x0.1 on SIC97 and SIC2004, x0.1 or x0.03
# on MODIS and KAUST; protocol.yaml deepspat_learning_rate): run once per candidate scale with DS_LR_SCALE and its own
# RESULTS directory (results_tuned_lr<scale>), then tools/merge_choices.py keeps the better by inner-CV score.
# Optional: -v NJOBS=k runs k folds in parallel (small datasets), DS_THREADS=t caps TF threads per fold,
# DS_LR_SCALE=x overrides the learning-rate scale passed by models.DeepSpat, RESULTS=... (default results2).
source ${GEO_REPO}/cluster/common.sh
module load R/4.5.2 >/dev/null 2>&1
# GEO_PYLIB: directory of the libpython the TensorFlow environments were built with (needed by reticulate on some clusters)
[ -n "${GEO_PYLIB:-}" ] && export LD_LIBRARY_PATH=$GEO_PYLIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
if [ "${DS_GPU:-0}" = 1 ]; then TFENV=${GEO_TFENV_GPU:-$HOME/tfenv_gpu}; else TFENV=${GEO_TFENV:-$HOME/tfenv}; fi
export RETICULATE_PYTHON=$TFENV/bin/python R_LIBS_USER=${R_LIBS_USER:-$HOME/Rlib} TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=2
echo "Rscript $(which Rscript) RETICULATE_PYTHON=$RETICULATE_PYTHON NJOBS=${NJOBS:-1} DS_LR_SCALE=${DS_LR_SCALE:-class default 0.1} DS_THREADS=${DS_THREADS:-all}"
ds=$1; shift
# Per-fold fallback: -v DS_FALLBACK=1 logs "<fold>\t<rate used or failed>" to $RESULTS/<ds>/deepspat_fallback.log;
# a fold that fails at the given rate is refit at x0.1, and one that fails both gets NaN predictions (cache removed afterwards).
[ "${DS_FALLBACK:-0}" = 1 ] && export DS_FALLBACK_LOG=${GEO_REPO}/${RESULTS:-results2}/$ds/deepspat_fallback.log
RESULTS=${RESULTS:-results2} NJOBS=${NJOBS:-1} python run_benchmark.py "$ds" "$@"
rc=$?; echo "end $(date -u +%FT%TZ) rc=$rc"; exit $rc

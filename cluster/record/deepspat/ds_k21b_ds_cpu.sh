#!/bin/bash
#$ -pe smp 16
# KAUST1 twelve new 1b fields (2026-11-20): copy of ds_run/ds_cpu.sh run from worktree k21b_ds (main 13845887 + K21 + the deepspat search space of dspilot).
#$ -q long
#$ -l h_rt=96:00:00
#$ -j y
#$ -o $HOME/geo_setup/ds_k21b/logs
# DeepSpat tuning pilot: runs in the worktree $HOME/geo_setup/dspilot (search space in tune.py,
# arch/r options in cluster/deepspat_fit.R), results in results_dspilot/<ds>. Array task i scores configuration i-1 (inner CV);
# without SGE_TASK_ID it is the final refit of the best configuration. DS_LR_SCALE = the learning rate already chosen per key.
# usage: qsub -t 2-9 -N dsp_c_<ds> [-q gpu -l gpu_card=1 -pe smp 4 -v DS_GPU=1,...] dspilot.sh <ds>
module load conda >/dev/null 2>&1 || true
source activate ${GEO_ENV} 2>/dev/null || conda activate ${GEO_ENV}
export TORCH_THREADS=${NSLOTS:-4} OMP_NUM_THREADS=${NSLOTS:-4} MKL_NUM_THREADS=${NSLOTS:-4} OMP_THREAD_LIMIT=${NSLOTS:-4}
cd $HOME/geo_setup/k21b_ds
echo "host $(hostname) job ${JOB_ID}.${SGE_TASK_ID:-0} start $(date -u +%FT%TZ) DS_LR_SCALE=$DS_LR_SCALE DS_GPU=${DS_GPU:-0}"
module load R/4.5.2 >/dev/null 2>&1
export LD_LIBRARY_PATH=/software/p/python/3.12.15/gcc/11.5.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
if [ "${DS_GPU:-0}" = 1 ]; then TFENV=${GEO_TFENV_GPU}; else TFENV=${GEO_TFENV}; fi
export RETICULATE_PYTHON=$TFENV/bin/python R_LIBS_USER=${R_LIBS_USER} TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=2
export RESULTS=results_dspilot N_CONFIGS=20 NJOBS=1 LARGE=1000000000
if [ -n "$SGE_TASK_ID" ] && [ "$SGE_TASK_ID" != undefined ]; then CFG_ONLY=$((SGE_TASK_ID - 1)) python tune.py "$1" DeepSpat
else  # 20-hour cap: configuration tasks run with h_rt=20:00:00; one killed by it has no partial -> placeholder, excluded
  P=results_dspilot/$1/tuning/partial/DeepSpat__holdout_0_0
  for i in $(seq 0 $((N_CONFIGS - 1))); do [ -f $P/$i.json ] || { printf '[Infinity, "not completed: configuration %s stopped by the 20-hour cap per configuration; excluded from selection"]\n' $i > $P/$i.json; echo "cfg $i capped"; }; done
  python tune.py "$1" DeepSpat; fi
rc=$?; echo "end $(date -u +%FT%TZ) rc=$rc"; exit $rc

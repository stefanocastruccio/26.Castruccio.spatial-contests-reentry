#!/bin/bash
#$ -q gpu
#$ -l gpu_card=1
#$ -pe smp 4
#$ -l h_rt=24:00:00
#$ -j y
#$ -o $HOME/geo_setup/lrfold/logs
# one deepspat inner fold at one learning-rate scale on one GPU (environment as cluster/deepspat_tune.sh,
# DS_GPU=1). Args: <rate> <dataset> <fold>. 20-hour cap per fold: timeout -> recorded as not completed.
W=$HOME/geo_setup/lrfold; rate=$1 ds=$2 k=$3; RES=$W/results_tuned_lr$rate
module load conda >/dev/null 2>&1 || true
source activate ${GEO_ENV} 2>/dev/null || conda activate ${GEO_ENV}
module load R/4.5.2 >/dev/null 2>&1
export LD_LIBRARY_PATH=/software/p/python/3.12.15/gcc/11.5.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export RETICULATE_PYTHON=${GEO_TFENV_GPU}/bin/python R_LIBS_USER=${R_LIBS_USER} TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=2
export DS_GPU=1 DS_LR_SCALE=$rate NJOBS=1 LARGE=1000000000 PYTHONUNBUFFERED=1
export TORCH_THREADS=${NSLOTS:-4} OMP_NUM_THREADS=${NSLOTS:-4} MKL_NUM_THREADS=${NSLOTS:-4} OMP_THREAD_LIMIT=${NSLOTS:-4}
echo "job $JOB_ID $(hostname -s) $(nvidia-smi -L 2>/dev/null | head -1) rate=$rate ds=$ds fold=$k start $(date '+%F %T %Z')"
timeout 20h python $HOME/geo_setup/lrfold/deepspat_lr_fold.py $W $RES $ds $k; rc=$?
[ $rc = 124 ] && printf '{"dataset": "%s", "fold": %s, "lr_scale": "%s", "score": null, "error": "not completed: stopped by the 20-hour cap"}\n' $ds $k $rate > $RES/$ds/tuning/folds/DeepSpat__holdout_0_0/fold$k.json
echo "end $(date '+%F %T %Z') rc=$rc"

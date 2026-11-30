#!/bin/bash
# ds_big: MODIS and heatonsim tasks only, on A40 GPUs (48 GB): they ran out of memory on 24 GB A10s (2026-11-17 22:48 EST).
# Full deepspat tuning. Pool worker, ONE task per GPU (deepspat needs ~8-16 GB). Code and results: pilot worktree
# $HOME/geo_setup/dspilot (search space arch x r x m x nsteps; learning-rate scale fixed per key), RESULTS=results_dspilot,
# N_CONFIGS=20 (configurations 0-8 of the pilot keys are reused: same seed and drawing order).
# cfg   <ds> <lr> <i>: CFG_ONLY=i tune.py (5 inner folds, LARGE=1e9), 20-hour cap -> [Infinity, "not completed ..."]
# final <ds> <lr> -  : tune.py once all 20 partial records exist (select by inner CV, refit, predict test)
W=$HOME/geo_setup/dspilot; R=$HOME/geo_setup/ds_big
module load conda >/dev/null 2>&1 || true
source activate ${GEO_ENV} 2>/dev/null || conda activate ${GEO_ENV}
module load R/4.5.2 >/dev/null 2>&1
export LD_LIBRARY_PATH=/software/p/python/3.12.15/gcc/11.5.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export RETICULATE_PYTHON=${GEO_TFENV_GPU}/bin/python R_LIBS_USER=${R_LIBS_USER} TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=2
export DS_GPU=1 RESULTS=results_dspilot N_CONFIGS=20 NJOBS=1 LARGE=1000000000 PYTHONUNBUFFERED=1
export TORCH_THREADS=${NSLOTS:-4} OMP_NUM_THREADS=${NSLOTS:-4} MKL_NUM_THREADS=${NSLOTS:-4} OMP_THREAD_LIMIT=${NSLOTS:-4}
cd $W; T0=$(date +%s); MAXSTART=$((50*3600))   # h_rt 72 h: start no task after 50 h (a task can take 20 h)
echo "worker job $JOB_ID on $(hostname -s) $(nvidia-smi -L 2>/dev/null | head -1) start $(date '+%F %T %Z')"
run() {
  set -- $1; local kind=$1 ds=$2 lr=$3 i=$4 t0=$(date +%s) rc
  export DS_LR_SCALE=$lr; local P=$W/results_dspilot/$ds/tuning/partial/DeepSpat__holdout_0_0
  case $kind in
    cfg) CFG_ONLY=$i timeout 20h python tune.py $ds DeepSpat; rc=$?
         [ $rc = 124 ] && printf '[Infinity, "not completed: configuration %s stopped by the 20-hour cap per configuration; excluded from selection"]\n' $i > $P/$i.json
         [ -f $P/$i.json ] || rc=99 ;;
    final) python tune.py $ds DeepSpat; rc=$? ;;
  esac
  echo "$kind $ds $lr $i rc=$rc secs=$(( $(date +%s) - t0 )) host=$(hostname -s) job=$JOB_ID end=$(date '+%F %T')" >> $R/status/done.txt
}
while true; do
  [ $(( $(date +%s) - T0 )) -gt $MAXSTART ] && { echo "50 h reached, no new task"; break; }
  left=0; took=0; n=0
  while read -r line; do
    n=$((n+1)); [ -d $R/claims/$n ] && continue; left=1
    set -- $line
    if [ $1 = final ]; then
      [ $(ls $W/results_dspilot/$2/tuning/partial/DeepSpat__holdout_0_0/*.json 2>/dev/null | wc -l) -ge 20 ] || continue
    fi
    mkdir $R/claims/$n 2>/dev/null || continue
    echo "$JOB_ID $(hostname -s) $(date '+%F %T')" > $R/claims/$n/by; took=1
    echo "$(date '+%F %T') start: $line"; run "$line" > $R/logs/task_$n.log 2>&1; echo "$(date '+%F %T') done: $line"
    break
  done < $R/tasks.txt
  [ $left = 0 ] && break
  [ $took = 0 ] && sleep 300
done
echo "worker end $(date '+%F %T %Z')"

#!/bin/bash
# KAUST1 twelve new 1b fields: GCN/GCNLabel GPU pool worker, copy of gcn_run/worker.sh run from the main worktree k21b (main has the GPU code).
# runs them from the scratch copy ~/geo_setup/gcn_timing/src (main's models.py + GPU patch, GCN re-admitted on 18 keys).
# cfg   <ds> <m> <i>: CFG_ONLY=i tune.py (5 inner folds, LARGE=1e9), 20-hour cap -> [inf, "not completed ..."]
# final <ds> <m>   : tune.py after all 20 partial records exist (select best, refit, predict test)
# default <ds> <m> : run_benchmark.py (default configuration) -> results_gcn_default
# usage: worker.sh <n_concurrent>
source $HOME/geo_setup/k21b/cluster/common.sh >/dev/null
S=$HOME/geo_setup/k21b; R=$HOME/geo_setup/gcn_k21b
cd $S; export LARGE=1000000000 NJOBS=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_THREADS=1
echo "worker job $JOB_ID on $(hostname -s) $(nvidia-smi -L 2>/dev/null | head -1) start $(date '+%F %T %Z')"
run() {  # one task line
  set -- $1; local kind=$1 ds=$2 m=$3 i=$4 t0=$(date +%s) rc
  case $kind in
    cfg) RESULTS=results_gcn CFG_ONLY=$i timeout 20h python tune.py $ds $m; rc=$?
         p=$S/results_gcn/$ds/tuning/partial/${m}__holdout_0_0/$i.json
         [ $rc = 124 ] && echo "[Infinity, \"not completed: configuration $i stopped by the 20-hour cap per configuration; excluded from selection\"]" > $p ;;
    final) RESULTS=results_gcn python tune.py $ds $m; rc=$? ;;
    default) RESULTS=results_gcn_default python run_benchmark.py $ds $m; rc=$? ;;
  esac
  echo "$kind $ds $m $i rc=$rc secs=$(( $(date +%s) - t0 )) host=$(hostname -s) job=$JOB_ID end=$(date '+%F %T')" >> $R/status/done.txt
}
loop() {
  local slot=$1
  while true; do
    local left=0 took=0 n=0
    while read -r line; do
      n=$((n+1)); [ -d $R/claims/$n ] && continue; left=1
      set -- $line
      if [ $1 = final ]; then  # ready only when the 20 configuration records exist
        [ $(ls $S/results_gcn/$2/tuning/partial/${3}__holdout_0_0/*.json 2>/dev/null | wc -l) -ge 20 ] || continue
      fi
      mkdir $R/claims/$n 2>/dev/null || continue
      echo "$JOB_ID $(hostname -s) $(date '+%F %T')" > $R/claims/$n/by; took=1
      echo "$(date '+%T') slot $slot start: $line"; run "$line" > $R/logs/task_$n.log 2>&1; echo "$(date '+%T') slot $slot done: $line"
      break
    done < $R/tasks.txt
    [ $left = 0 ] && return
    [ $took = 0 ] && sleep 300
  done
}
for k in $(seq 1 ${1:-3}); do loop $k & sleep 20; done; wait
echo "worker end $(date '+%F %T %Z')"

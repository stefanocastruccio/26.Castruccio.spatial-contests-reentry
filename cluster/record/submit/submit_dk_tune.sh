#!/bin/bash -i
# equal-budget tuning of DeepKrigingCoordsOnly, DeepKriging, TrendDeepKriging on the keys where they apply.
# Waits until every heatonsim job has ended. The tune function is a copy of cluster/submit_fullinfo.sh's (20 configurations as
# tc_<ds>_<model> array tasks, then tf_<ds>_<model>, LARGE=1000000000, 16 cores, CPU queue); submission through the qsub wrapper
# (node-share cap, <= 94 jobs) at priority -400 (below everything else of ours). Skips any pair whose tuning record already exists.
export QSUB_PRIO=-400
cd ${GEO_REPO}
source cluster/common.sh >/dev/null 2>&1
export PATH=$HOME/geo_setup/qsub_cap:$PATH
mkdir -p cluster_logs
tune() {  # tune <dataset> <model> [extra qsub args]  (as in cluster/submit_fullinfo.sh)
  local ds=$1 m=$2; shift 2
  ls results_tuned/$ds/tuning/${m}__*.json >/dev/null 2>&1 && { echo "skip $ds $m (exists)"; return; }
  qsub -terse -t 1-20 -N tc_${ds}_$m -o cluster_logs -l h_rt=168:00:00 -v LARGE=1000000000 "$@" cluster/tune_cfg.sh $ds $m; sleep 0.2
  qsub -terse -hold_jid tc_${ds}_$m -N tf_${ds}_$m -o cluster_logs -l h_rt=96:00:00 -v LARGE=1000000000 "$@" cluster/tune_final.sh $ds $m; sleep 0.2
}
echo "$(date "+%F %T") submitting"
while read ds m st; do
  echo "$(date '+%F %T') $ds $m"; tune $ds $m
done < ${LIST:-$HOME/geo_setup/dk_tune_list.txt}
echo "$(date '+%F %T') all submitted"

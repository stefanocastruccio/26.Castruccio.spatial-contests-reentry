#!/bin/bash
#$ -q long
#$ -pe smp 16
#$ -l h_rt=48:00:00
#$ -cwd
#$ -j y
# Score one tuning configuration (inner CV on the training data): qsub -t 1-20 -N tc_<ds>_<model> tune_cfg.sh <dataset> <ModelClass>
source ${GEO_REPO}/cluster/common.sh
# 20-hour cap per configuration (protocol.yaml): a configuration still running after 20 hours is recorded as not completed
# (score inf) and left out of the selection by tune_final.sh. In the study a watcher applied the same rule
# (cluster/record/cap/cap20.sh); here the job applies it itself.
i=$((SGE_TASK_ID - 1))
CFG_ONLY=$i NJOBS=1 timeout 20h python tune.py "$1" "$2"
rc=$?
if [ $rc = 124 ]; then
  d=${RESULTS:-results_tuned}/$1/tuning/partial/${2}__holdout_0_0; mkdir -p $d
  echo "[Infinity, \"not completed: configuration $i stopped by the 20-hour cap per configuration; excluded from selection\"]" > $d/$i.json
fi
echo "end $(date -u +%FT%TZ) rc=$rc"; exit $rc

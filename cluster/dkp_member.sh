#!/bin/bash
#$ -q long
#$ -pe smp 16
#$ -l h_rt=24:00:00
#$ -cwd
#$ -j y
# One DeepKriging-P ensemble member: qsub -t 1-5 -N dkm_<ds> dkp_member.sh <dataset> <ModelClass>
# Task k trains member k-1 and saves it as a checkpoint next to the result file; no prediction.
source ${GEO_REPO}/cluster/common.sh
RESULTS=results2 NJOBS=1 DK_ONLY=$((SGE_TASK_ID - 1)) python run_benchmark.py "$1" "$2"
rc=$?; echo "end $(date -u +%FT%TZ) rc=$rc"; exit $rc

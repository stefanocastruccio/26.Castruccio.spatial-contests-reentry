#!/bin/bash
#$ -q long
#$ -pe smp 16
#$ -l h_rt=24:00:00
#$ -cwd
#$ -j y
# After all configurations are scored: pick the best, refit on all training data, score the test set.
# qsub -hold_jid tc_<ds>_<model> -N tf_<ds>_<model> tune_final.sh <dataset> <ModelClass>
source ${GEO_REPO}/cluster/common.sh
NJOBS=1 python tune.py "$1" "$2"
rc=$?; echo "end $(date -u +%FT%TZ) rc=$rc"; exit $rc

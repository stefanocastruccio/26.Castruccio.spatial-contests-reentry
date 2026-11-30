#!/bin/bash
#$ -q long
#$ -pe smp 16
#$ -l h_rt=72:00:00
#$ -cwd
#$ -j y
# Default-configuration runs of the given models on one dataset (all outer folds), cached per fold in results2.
# qsub -N dr_<ds> default_run.sh <dataset> <ModelClass> [ModelClass ...]
source ${GEO_REPO}/cluster/common.sh
ds=$1; shift
RESULTS=results2 NJOBS=1 python run_benchmark.py "$ds" "$@"
rc=$?; echo "end $(date -u +%FT%TZ) rc=$rc"; exit $rc

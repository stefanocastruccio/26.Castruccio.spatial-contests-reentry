#!/bin/bash
#$ -q long
#$ -pe smp 16
#$ -l h_rt=4:00:00
#$ -cwd
#$ -j y
# After all members of a dataset are saved: load them, predict the test set, write the result CSVs.
# qsub -hold_jid dkm_<ds> -N dkf_<ds> dkp_final.sh <dataset> <ModelClass> [ModelClass ...]
source ${GEO_REPO}/cluster/common.sh
ds=$1; shift
RESULTS=results2 NJOBS=1 python run_benchmark.py "$ds" "$@"
rc=$?; echo "end $(date -u +%FT%TZ) rc=$rc"; exit $rc

#!/bin/bash
#$ -N cerra_p8514
#$ -q long
#$ -pe smp 1
#$ -l h_rt=604800
#$ -j y
# 4 parallel download jobs (same request per month), Alps + Carpathians + Pyrenees.
# usage: qsub -o LOG precip_chunk.sh Y0 Y1 OUTDIR   (OUTDIR = the Alpine output folder; region folders get _<region>)
export LD_LIBRARY_PATH=<PYTHON_PREFIX>/lib
echo "start $(date '+%F %T %Z') on $(hostname) years $1-$2 out $3"
EXTRA_REGIONS=carpathians,pyrenees PRECIP_OUT=$3 <SETUP>/cerraenv/bin/python -u <SETUP>/cerra/download_precip_history.py $1 $2
echo "end $(date '+%F %T %Z') rc=$?"

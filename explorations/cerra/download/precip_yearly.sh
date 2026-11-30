#!/bin/bash
#$ -N cerra_p8514
#$ -q long
#$ -pe smp 1
#$ -l h_rt=604800
#$ -j y
# one-request-per-chunk downloader (download_precip_onerequest.py), same files as precip_chunk.sh.
# usage: qsub -o LOG precip_yearly.sh Y0 Y1 OUTDIR [SKIP_ALPS]   (job name kept so the temperature watcher still waits)
export LD_LIBRARY_PATH=<PYTHON_PREFIX>/lib
echo "start $(date '+%F %T %Z') on $(hostname) years $1-$2 out $3 skip_alps ${4:-0}"
SKIP_ALPS=${4:-0} EXTRA_REGIONS=carpathians,pyrenees PRECIP_OUT=$3 <SETUP>/cerraenv/bin/python -u <SETUP>/cerra/download_precip_onerequest.py $1 $2
echo "end $(date '+%F %T %Z') rc=$?"

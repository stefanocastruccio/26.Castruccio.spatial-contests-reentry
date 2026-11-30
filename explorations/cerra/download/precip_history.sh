#!/bin/bash
#$ -N cerra_precip
#$ -q long
#$ -pe smp 1
#$ -l h_rt=604800
#$ -j y
#$ -o <SETUP>/cerra/precip_history.log
# CERRA-Land precipitation history 2015-2019; starts after the t2m history job (<JOB9>) ends.
export LD_LIBRARY_PATH=<PYTHON_PREFIX>/lib
echo "start $(date '+%F %T %Z') on $(hostname)"
<SETUP>/cerraenv/bin/python -u <SETUP>/cerra/download_precip_history.py 2015 2019
echo "end $(date '+%F %T %Z') rc=$?"

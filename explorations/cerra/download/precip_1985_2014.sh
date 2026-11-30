#!/bin/bash
#$ -N cerra_p8514
#$ -q long
#$ -pe smp 1
#$ -l h_rt=604800
#$ -j y
#$ -o <SETUP>/cerra/precip_1985_2014.log
# CERRA-Land precipitation 1985-2014 (longer archive for the sparse test). Same request as 2015-2019.
export LD_LIBRARY_PATH=<PYTHON_PREFIX>/lib
echo "start $(date '+%F %T %Z') on $(hostname)"
EXTRA_REGIONS=carpathians,pyrenees PRECIP_OUT=<REPO>/data/cerra/precip_history_1985_2014 <SETUP>/cerraenv/bin/python -u <SETUP>/cerra/download_precip_history.py 1985 2014
echo "end $(date '+%F %T %Z') rc=$?"

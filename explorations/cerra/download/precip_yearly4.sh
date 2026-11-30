#!/bin/bash
#$ -N cerra_p8514
#$ -q long
#$ -pe smp 1
#$ -l h_rt=604800
#$ -j y
# yearly-request replacement for precip_chunk4.sh: 2010-2014 (three regions), then 2015-2019 for the
# Carpathians and Pyrenees (Alpine 2015-2019 files exist in precip_history/ and are only compared, not rewritten).
D=<REPO>/data/cerra
bash <SETUP>/cerra/precip_yearly.sh 2010 2014 $D/precip_history_1985_2014
bash <SETUP>/cerra/precip_yearly.sh 2015 2019 $D/precip_history

#!/bin/bash
#$ -N cerra_p8514
#$ -q long
#$ -pe smp 1
#$ -l h_rt=604800
#$ -j y
#$ -o <SETUP>/cerra/precip_2010_2019.log
# 4th parallel job: 2010-2014 (all three regions), then 2015-2019 for the Carpathians and
# Pyrenees (the Alpine 2015-2019 files already exist in precip_history/ and are skipped, not re-requested... only the
# extra-region crops are written). Never 2020 or later.
D=<REPO>/data/cerra
bash <SETUP>/cerra/precip_chunk.sh 2010 2014 $D/precip_history_1985_2014
bash <SETUP>/cerra/precip_chunk.sh 2015 2019 $D/precip_history

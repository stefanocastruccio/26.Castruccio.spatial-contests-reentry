#!/bin/bash
#$ -l gpu_card=1
#$ -pe smp 4
#$ -l h_rt=72:00:00
#$ -j y
#$ -o $HOME/geo_setup/ds_big/logs
exec $HOME/geo_setup/ds_big/worker.sh

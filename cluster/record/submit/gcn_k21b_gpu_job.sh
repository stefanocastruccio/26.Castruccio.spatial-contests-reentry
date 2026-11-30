#!/bin/bash
#$ -q gpu
#$ -l gpu_card=1
#$ -pe smp 4
#$ -l h_rt=72:00:00
#$ -j y
#$ -o $HOME/geo_setup/gcn_k21b/logs
exec $HOME/geo_setup/gcn_k21b/worker.sh 3

#!/bin/bash
#$ -q gpu
#$ -l gpu_card=1
#$ -pe smp 4
#$ -l h_rt=72:00:00
#$ -j y
#$ -cwd
#$ -o logs
exec ${GEO_RUN:-$HOME/gcn_run}/worker.sh 3

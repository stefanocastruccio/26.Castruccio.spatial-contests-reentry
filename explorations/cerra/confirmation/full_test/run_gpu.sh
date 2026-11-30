#!/bin/bash
#$ -q gpu
#$ -l gpu_card=1
#$ -pe smp 8
#$ -l h_rt=43200
#$ -j y
# Full test: one diffusion run. usage: qsub -N ... run_gpu.sh MODE [nosk]
R=<REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
echo "start $(date '+%F %T %Z') on $(hostname) args $*"; nvidia-smi --query-gpu=name --format=csv,noheader
cd $R/full_test; mkdir -p out
PRECIP_DIR=$R/data/links/alps_2017_2025 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 python3 diffusion_scale.py "$@" > out/diffusion_$1${2:+_$2}.log 2>&1
echo "end $(date '+%F %T %Z') rc=$?"

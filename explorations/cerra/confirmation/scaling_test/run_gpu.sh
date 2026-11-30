#!/bin/bash
#$ -q gpu
#$ -l gpu_card=1
#$ -pe smp 8
#$ -l h_rt=36000
#$ -j y
# Preliminary scaling / zero-shot test (DESIGN.md): one diffusion run. usage: qsub -N scale_<tag> -o LOG run_gpu.sh MODE [nosk]
R=<PAPER_REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
echo "start $(date '+%F %T %Z') on $(hostname) args $*"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $R/explorations/cerra/scaling_test; mkdir -p out
PRECIP_DIR=$R/data/cerra/precip_history PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 python3 diffusion_scale.py "$@" > out/diffusion_$1${2:+_$2}.log 2>&1
echo "end $(date '+%F %T %Z') rc=$?"; tail -n 3 out/diffusion_$1${2:+_$2}.log

#!/bin/bash
#$ -q gpu
#$ -l gpu_card=1
#$ -pe smp 8
#$ -l h_rt=3600
#$ -j y
R=<PAPER_REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
cd $R/explorations/cerra/scaling_test
for m in "A28" "carpathians"; do PRECIP_DIR=$R/data/cerra/precip_history PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 python3 diag_diffusion.py $m; done

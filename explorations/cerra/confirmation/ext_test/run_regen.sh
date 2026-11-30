#!/bin/bash
#$ -l gpu_card=1
#$ -pe smp 8
#$ -l h_rt=7200
#$ -j y
# usage qsub -q gpu@<host> run_regen.sh MODEL TASK DATE OUTFILE   (env FULL=1 for a full replay)
R=<REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
echo "start $(date '+%F %T %Z') on $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader
PRECIP_DIR=$R/data/links/alps_2017_2025 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 python3 $R/ext_test/regen_day.py "$@"
echo "end $(date '+%F %T %Z') rc=$?"

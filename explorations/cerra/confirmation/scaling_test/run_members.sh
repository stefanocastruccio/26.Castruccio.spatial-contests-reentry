#!/bin/bash
#$ -q long
#$ -pe smp 16
#$ -l h_rt=21600
#$ -j y
# Addendum P members. usage: qsub -N ... run_members.sh ARGS... (passed to members_scale.py)
R=<PAPER_REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
cd $R/explorations/cerra/scaling_test; export PRECIP_DIR=$R/data/cerra/precip_history PYTHONUNBUFFERED=1
OMP_NUM_THREADS=$NSLOTS OPENBLAS_NUM_THREADS=$NSLOTS MKL_NUM_THREADS=$NSLOTS python3 members_scale.py "$@" > out/members_$(echo "$@" | tr ' ' _).log 2>&1
echo "end rc=$?"

#!/bin/bash
#$ -q long
#$ -pe smp 16
#$ -l h_rt=43200
#$ -j y
# Full test CPU job. usage: qsub -N ... [-pe smp N] run_job.sh SCRIPT ARGS...   (log: out/<script>_<args>.log)
R=<REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
cd $R/full_test; export PRECIP_DIR=$R/data/links/alps_2017_2025 PYTHONUNBUFFERED=1
N=${NSLOTS:-16}; L=out/$(echo "$@" | tr ' ' _ | sed 's/\.py//').log
if [ "$1 $2" = "rk_borrowed.py fit" ]; then T=1; else T=$N; fi
NJ=$N OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T python3 "$@" > $L 2>&1
echo "end rc=$?"

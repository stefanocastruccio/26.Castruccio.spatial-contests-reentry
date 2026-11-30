#!/bin/bash
#$ -q long
#$ -pe smp 16
#$ -l h_rt=43200
#$ -j y
# Extended test CPU job. usage: qsub -N ... run_job.sh SCRIPT ARGS...   (log: out/<script>_<args>.log)
R=<REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
cd $R/ext_test; export PRECIP_DIR=$R/data/links/alps_2017_2025 PYTHONUNBUFFERED=1
N=${NSLOTS:-16}; L=out/$(echo "$@" | tr ' ' _ | sed 's/\.py//').log
case "$1" in cgsk.py|cgsk_ess.py|rk_ext.py) T=1;; *) T=$N;; esac   # day-parallel scripts: one BLAS thread per worker
NJ=$N OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T python3 "$@" > $L 2>&1
echo "end rc=$?"

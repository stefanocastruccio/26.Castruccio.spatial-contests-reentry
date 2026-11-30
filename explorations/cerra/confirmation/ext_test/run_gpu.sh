#!/bin/bash
#$ -q gpu
#$ -l gpu_card=1
#$ -pe smp 8
#$ -l h_rt=43200
#$ -j y
# Extended test: diffusion predictions on the 196 days from the ../full_test checkpoint. usage: qsub -N ... run_gpu.sh MODE [nosk]
R=<REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
echo "start $(date '+%F %T %Z') on $(hostname) args $*"; nvidia-smi --query-gpu=name --format=csv,noheader
E=$R/ext_test; cd $R/full_test; case "$1" in carpathians|pyrenees) TAG=$1_nosk;; *) TAG=$1${2:+_$2};; esac
SCALE_OUT=$E/out TEST_DAYS=wet2021_2025 CKPT=$R/full_test/out/diffusion_${TAG}_ema.pt PREDICT_ONLY=_ext \
  PRECIP_DIR=$R/data/links/alps_2017_2025 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 python3 diffusion_scale.py "$@" > $E/out/diffusion_$TAG.log 2>&1
rc=$?
for k in pred members; do for t in sparse2 sparse05; do mv $E/out/${k}_diffusion_${TAG}_ext_$t.npy $E/out/${k}_diffusion_${TAG}_$t.npy; done; done
echo "end $(date '+%F %T %Z') rc=$rc"

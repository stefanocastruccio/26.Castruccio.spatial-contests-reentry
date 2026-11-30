#!/bin/bash
#$ -q gpu
#$ -l gpu_card=1
#$ -pe smp 8
#$ -l h_rt=14400
#$ -j y
# Deviation 2: test re-prediction (32 samples, kept as Addendum P members) with the sampler chosen on validation.
R=<PAPER_REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
cd $R/explorations/cerra/scaling_test
[ "$1" = A3 ] && export CKPT=$R/explorations/cerra/sparse_test/out/diffusion_ema.pt
PREDICT_ONLY=_fix DDIM=250 CLIPQ=0.9999 AGG=mean NTEST_SAMPLES=32 PRECIP_DIR=$R/data/cerra/precip_history PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 \
  python3 diffusion_scale.py "$@" > out/fix_$1${2:+_$2}.log 2>&1
echo "end rc=$?"

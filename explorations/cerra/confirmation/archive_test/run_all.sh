#!/bin/bash
# Archive test (DESIGN.md) on one 16-core node. Run from this directory:
#   PRECIP_DIR=<repo>/data/cerra/precip_history bash run_all.sh
# Outputs in out/ (scores.json is the result). About 1-2 h.
set -e
cd "$(dirname "$0")"; mkdir -p out
export PYTHONUNBUFFERED=1
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 archive_methods.py > out/archive.log 2>&1 &
THREADS=4 OMP_NUM_THREADS=4 python3 unet.py > out/unet.log 2>&1 &
for s in val test; do for t in blocks random; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 rk.py $s $t > out/rk_${s}_$t.log 2>&1 &
done; done
wait
for t in blocks random; do OMP_NUM_THREADS=8 python3 tabicl_run.py $t > out/tabicl_$t.log 2>&1 & done
wait
python3 score.py | tee out/scores.txt

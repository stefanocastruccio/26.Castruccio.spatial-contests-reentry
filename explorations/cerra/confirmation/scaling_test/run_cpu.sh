#!/bin/bash
#$ -N scale_cpu
#$ -q long
#$ -pe smp 16
#$ -l h_rt=43200
#$ -j y
#$ -o <JOB_LOG_DIR>/cerra/scale_cpu.log
# Preliminary scaling / zero-shot test (DESIGN.md): S1-S4 and Z2 on one 16-core node.
R=<PAPER_REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
echo "start $(date '+%F %T %Z') on $(hostname)"
cd $R/explorations/cerra/scaling_test; mkdir -p out; export PRECIP_DIR=$R/data/cerra/precip_history PYTHONUNBUFFERED=1
T4="OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4"
for a in A3 A12 A28; do env $T4 python3 arch_lin.py $a > out/arch_lin_$a.log 2>&1 & done
for r in carpathians pyrenees; do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 rk_borrowed.py fit $r > out/rkb_fit_$r.log 2>&1 & done
wait
for a in A12 A28; do for t in sparse2 sparse05; do env $T4 python3 tabicl_arch.py $a $t > out/tabicl_arch_${a}_$t.log 2>&1 & done; done
wait
for r in carpathians pyrenees; do for s in val test; do for t in sparse2 sparse05; do
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 rk_borrowed.py pred $r $s $t > out/rkb_${r}_${s}_$t.log 2>&1 &
done; done; done
wait
echo "end $(date '+%F %T %Z')"; tail -qn 1 out/*.log

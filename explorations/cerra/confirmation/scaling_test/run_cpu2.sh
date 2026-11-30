#!/bin/bash
#$ -q long
#$ -pe smp 16
#$ -l h_rt=43200
#$ -j y
# Deviation 1 (DESIGN.md): the steps of run_cpu.sh that had not finished, split into separate 16-core jobs.
# usage: qsub -N scale_<x> -o LOG [-pe smp N] run_cpu2.sh tabicl ARCH TASK | fit REGION | pred
R=<PAPER_REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
echo "start $(date '+%F %T %Z') on $(hostname) args $*"
cd $R/explorations/cerra/scaling_test; export PRECIP_DIR=$R/data/cerra/precip_history PYTHONUNBUFFERED=1
T4="OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4"
case $1 in
tabicl) OMP_NUM_THREADS=$NSLOTS OPENBLAS_NUM_THREADS=$NSLOTS MKL_NUM_THREADS=$NSLOTS python3 tabicl_arch.py $2 $3 > out/tabicl_arch_$2_$3.log 2>&1 & ;;
fit) NJ=$NSLOTS OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 rk_borrowed.py fit $2 > out/rkb_fit_$2.log 2>&1 & ;;
pred) for r in carpathians pyrenees; do for s in val test; do for t in sparse2 sparse05; do
        OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 rk_borrowed.py pred $r $s $t > out/rkb_${r}_${s}_$t.log 2>&1 &
      done; done; done ;;
esac
wait; echo "end $(date '+%F %T %Z')"

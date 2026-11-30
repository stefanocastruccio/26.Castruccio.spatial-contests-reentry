#!/bin/bash
# Blind choices that replace test-informed ones (protocol.yaml blind_choices):
#  1. local vs random context for TabPFN, TabPFN-3.5 and TabICL where the training set exceeds the context (MODIS, KAUST):
#     the existing tuning is the "local" arm; this submits the same configurations with CTX_MODE=random into
#     results_tuned_ctxrandom/<ds>; inner CV then chooses per model (tools/merge_choices.py).
#  2. the learning-rate scale of deepspat: one inner-CV + final run per rate into results_tuned_lr<rate>/<ds>; x1 and x0.1
#     on the small datasets, x0.1 and x0.03 on the large ones (x1 diverges there).
# usage: bash cluster/submit_blindchoices.sh [ctx] [deepspat]
cd "$(dirname "$0")/.."
mkdir -p cluster_logs
PARTS=${@:-"ctx deepspat"}
tune() {  # tune <results dir> <dataset> <model> [extra qsub args]
  local R=$1 ds=$2 m=$3; shift 3
  ls $R/$ds/tuning/${m}__*.json >/dev/null 2>&1 && return
  qsub -terse -t 1-20 -N tc_${ds}_${m}_$R -o cluster_logs -l h_rt=168:00:00 -v RESULTS=$R "$@" cluster/tune_cfg.sh $ds $m; sleep 0.2
  qsub -terse -hold_jid tc_${ds}_${m}_$R -N tf_${ds}_${m}_$R -o cluster_logs -l h_rt=96:00:00 -v RESULTS=$R "$@" cluster/tune_final.sh $ds $m; sleep 0.2
}
for part in $PARTS; do case $part in
ctx)
  for ds in ${CTX_DS:-heaton kaust1a1 kaust1a2 kaust3a1z1 kaust3a1z2 kaust3a2z1 kaust3a2z2 kaust3a1z1f kaust3a1z2f kaust3a2z1f kaust3a2z2f}; do
    for m in TabPFN TabICL; do tune results_tuned_ctxrandom $ds $m -v CTX_MODE=random; done
    # TabPFN-3.5's 50,000-row context covers the KAUST 3a training sets (45,000), so random = local there
    case $ds in heaton|heatonsim|kaust1a1|kaust1a2|kaust21*)
      [ -n "$TABPFN_TOKEN" ] && tune results_tuned_ctxrandom $ds TabPFN35 -q gpu -l gpu_card=1 -v CTX_MODE=random,TABPFN_TOKEN,TABPFN_DEVICE=cuda,TABPFN35=1 ;;
    esac
  done ;;
deepspat)
  for ds in ${DS_SMALL-sic97 sic97n sic2004 sic2004f}; do for r in 1 0.1; do
    ls results_tuned_lr$r/$ds/tuning/DeepSpat__*.json >/dev/null 2>&1 && continue
    qsub -terse -N dst_${ds}_$r -v RESULTS=results_tuned_lr$r,DS_LR_SCALE=$r cluster/deepspat_tune.sh $ds; sleep 0.2
  done; done
  for ds in ${DS_LARGE:-heaton kaust3a1z1 kaust3a2z1 kaust3a2z2 kaust3a1z1f kaust3a2z1f kaust3a2z2f}; do for r in 0.1 0.03; do
    ls results_tuned_lr$r/$ds/tuning/DeepSpat__*.json >/dev/null 2>&1 && continue
    qsub -terse -N dst_${ds}_$r -q gpu -l gpu_card=1 -pe smp 4 -v DS_GPU=1,RESULTS=results_tuned_lr$r,DS_LR_SCALE=$r cluster/deepspat_tune.sh $ds; sleep 0.2
  done; done ;;
esac; done

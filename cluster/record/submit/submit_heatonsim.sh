#!/bin/bash
# Full-information leaderboards: the same information as the original participants (models.FULL).
#   sic2004f, sic2004ef            : SIC2004 routine / emergency + the ten earlier days (their mean at the 200 stations)
#   kaust3a1z1f ... kaust3a2z2f    : KAUST 3a + the other variable of the pair
# Every applicable entrant: default run (results2) and equal-budget tuning (results_tuned), exactly as on the base
# leaderboards; TabPFN-3.5 on the GPU queue (needs TABPFN_TOKEN); deepspat untuned (lr x1 on SIC2004, class default x0.1
# on KAUST, per-fold fallback); DeepKriging-P defaults on KAUST as five member jobs, as before.
# Skips anything already done. usage: bash cluster/submit_fullinfo.sh [dataset ...]
cd ${GEO_REPO}
mkdir -p cluster_logs
DS=${@:-"sic2004f sic2004ef kaust3a1z1f kaust3a1z2f kaust3a2z1f kaust3a2z2f"}

tune() {  # tune <dataset> <model> [extra qsub args]
  local ds=$1 m=$2; shift 2
  ls results_tuned/$ds/tuning/${m}__*.json >/dev/null 2>&1 && return
  qsub -terse -t 1-20 -N tc_${ds}_$m -o cluster_logs -l h_rt=168:00:00 -v LARGE=1000000000 "$@" cluster/tune_cfg.sh $ds $m; sleep 0.2
  qsub -terse -hold_jid tc_${ds}_$m -N tf_${ds}_$m -o cluster_logs -l h_rt=96:00:00 -v LARGE=1000000000 "$@" cluster/tune_final.sh $ds $m; sleep 0.2
}

for ds in $DS; do
  # applicable entrants (protocol.yaml) and the tuned ones (tune.SPACE)
  read -r ALL TUNED < <(python -c "
import sys, yaml; sys.path.insert(0, '.'); import models as M, tune
E = [e['class'] for e in yaml.safe_load(open('protocol.yaml'))['entrants'] if M.applies(getattr(M, e['class']), '$ds')]
T = {e['class'] for e in yaml.safe_load(open('protocol.yaml'))['entrants'] if e.get('tuned') is not False or e['class'] == 'LinearTrend'}
print(','.join(E), ','.join(m for m in E if m in tune.SPACE and m in T))")
  for m in ${ALL//,/ }; do
    ls results2/$ds/cache/${m}__*.csv >/dev/null 2>&1 && continue
    case $m in
      TabPFN35) [ -n "$TABPFN_TOKEN" ] && qsub -terse -N dr_${ds}_$m -o cluster_logs -q gpu -l gpu_card=1 \
                  -v TABPFN_TOKEN,TABPFN_DEVICE=cuda,TABPFN35=1 cluster/default_run.sh $ds $m ;;
      DeepSpat) lr=""; [[ $ds == sic* ]] && lr="-v DS_LR_SCALE=1"; [[ $ds == heaton* ]] && lr="-q gpu -l gpu_card=1 -pe smp 4 -v DS_GPU=1"   # GPU as for MODIS
                qsub -terse -N ds_$ds -v DS_FALLBACK=1 $lr cluster/deepspat_run.sh $ds DeepSpat ;;
      DeepKrigingPaperCoordsOnly|TrendDeepKrigingPaper|DeepKrigingPaper)
                if [[ $ds == kaust* || $ds == heaton* ]]; then   # heatonsim as MODIS (members + final)
                  qsub -terse -t 1-5 -N dkm_${ds}_$m -o cluster_logs cluster/dkp_member.sh $ds $m; sleep 0.2
                  qsub -terse -hold_jid dkm_${ds}_$m -N dkf_${ds}_$m -o cluster_logs cluster/dkp_final.sh $ds $m
                else qsub -terse -N dr_${ds}_$m -o cluster_logs cluster/default_run.sh $ds $m; fi ;;
      *)        qsub -terse -N dr_${ds}_$m -o cluster_logs cluster/default_run.sh $ds $m ;;
    esac; sleep 0.2
  done
  for m in ${TUNED//,/ }; do
    if [ $m = TabPFN35 ]; then
      [ -n "$TABPFN_TOKEN" ] && tune $ds $m -q gpu -l gpu_card=1 -v TABPFN_TOKEN,TABPFN_DEVICE=cuda,TABPFN35=1
    else tune $ds $m; fi
  done
done

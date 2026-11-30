#!/bin/bash
# Public copy: datasets run during development but not reported in the paper are removed from the lists.
# Usage (as run, from the working copy): bash cluster/submit_round2.sh [part ...]   parts: vecchia localctx modis tabpfn35
#  vecchia  : Vecchia GP defaults on every dataset, equal-budget tuning on the ten leaderboards and a dataset not reported in the paper
#  localctx : TabPFN v2 and TabICL rerun with local context on the large datasets (defaults and tuning; old runs archived)
#  modis    : re-tune every tuned model on MODIS with inner folds built from the real cloud masks (old tuning archived)
#  tabpfn35 : TabPFN-3.5 defaults and tuning (needs TABPFN_TOKEN in the environment; GPU queue)
cd "$(dirname "$0")/.."
mkdir -p cluster_logs archive_round1
PARTS=${@:-"vecchia localctx modis"}
ALLDS="sic97 sic2004 sic2004e heaton kaust1a1 kaust1a2 kaust3a1z1 kaust3a1z2 kaust3a2z1 kaust3a2z2"
TUNEDS="sic97 sic2004 sic2004e heaton kaust1a1 kaust1a2 kaust3a1z1 kaust3a1z2 kaust3a2z1 kaust3a2z2"
LARGEDS="heaton kaust1a1 kaust1a2 kaust3a1z1 kaust3a1z2 kaust3a2z1 kaust3a2z2"

tune() {  # tune <dataset> <model> [extra qsub args]
  local ds=$1 m=$2; shift 2
  ls results_tuned/$ds/tuning/${m}__*.json >/dev/null 2>&1 && return
  qsub -terse -t 1-20 -N tc_${ds}_$m -o cluster_logs -l h_rt=168:00:00 -v LARGE=1000000000 "$@" cluster/tune_cfg.sh $ds $m; sleep 0.2
  qsub -terse -hold_jid tc_${ds}_$m -N tf_${ds}_$m -o cluster_logs -l h_rt=96:00:00 -v LARGE=1000000000 "$@" cluster/tune_final.sh $ds $m; sleep 0.2
}
archive() {  # archive <results dir> <dataset> <model>: move cached predictions, tuning records and partial scores aside
  local R=$1 ds=$2 m=$3 A=archive_round1/$1/$2
  mkdir -p $A/cache $A/tuning/partial
  mv $R/$ds/cache/${m}__*.csv $A/cache/ 2>/dev/null
  mv $R/$ds/tuning/${m}__*.json $A/tuning/ 2>/dev/null
  mv $R/$ds/tuning/partial/${m}__* $A/tuning/partial/ 2>/dev/null
}

for part in $PARTS; do case $part in
vecchia)
  for ds in $ALLDS; do qsub -terse -N dr_${ds}_VecchiaGP -o cluster_logs cluster/default_run.sh $ds VecchiaGP; sleep 0.2; done
  for ds in $TUNEDS; do tune $ds VecchiaGP; done ;;
localctx)
  for ds in $LARGEDS; do for m in TabPFN TabICL; do
    archive results2 $ds $m; archive results_tuned $ds $m
    qsub -terse -N dr_${ds}_$m -o cluster_logs cluster/default_run.sh $ds $m; sleep 0.2
    [ $ds = heaton ] || tune $ds $m   # MODIS is re-tuned in part "modis"
  done; done ;;
modis)
  MODELS="IDW LinearTrend OrdinaryKriging RegressionKriging UniversalKriging GaussianProcess RandomForest RFsp RFResidualKriging CoordMLP CoordCovMLP TrendCoordMLP DeepKrigingPaperCoordsOnly DeepKrigingPaper TrendDeepKrigingPaper Diffusion FlowMatching GeoCLIPMLP GeoCLIPOnly SatCLIPMLP TabPFN TabICL GradientBoosting NNGLS NeuralProcess"  # VecchiaGP: tuned with cloud folds in part "vecchia"
  for m in $MODELS; do archive results_tuned heaton $m; tune heaton $m -v CLOUD_FOLDS=1; done ;;
tabpfn35)
  [ -n "$TABPFN_TOKEN" ] || { echo "TABPFN_TOKEN not set: skipping TabPFN-3.5"; continue; }
  for ds in $ALLDS; do
    qsub -terse -N dr_${ds}_TabPFN35 -o cluster_logs -q gpu -l gpu_card=1 -v TABPFN_TOKEN,TABPFN_DEVICE=cuda,TABPFN35=1 cluster/default_run.sh $ds TabPFN35; sleep 0.2
  done
  for ds in $TUNEDS; do tune $ds TabPFN35 -q gpu -l gpu_card=1 -v TABPFN_TOKEN,TABPFN_DEVICE=cuda,TABPFN35=1; done ;;
esac; done

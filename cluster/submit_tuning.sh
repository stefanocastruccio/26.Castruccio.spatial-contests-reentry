#!/bin/bash
# Submit full-data nested tuning (5 inner folds on the whole training set) for the large datasets:
# one 20-task array per (dataset, model) scoring the configurations, then one final job that picks the best and refits.
# Skips (dataset, model) pairs whose tuning JSON already exists. usage: bash cluster/submit_tuning.sh [dataset ...]
cd "$(dirname "$0")/.."
DS=${@:-"heaton kaust3a1z1 kaust3a1z2 kaust3a2z1 kaust3a2z2 kaust1a1 kaust1a2"}
MODELS="IDW LinearTrend OrdinaryKriging RegressionKriging UniversalKriging GaussianProcess RandomForest RFsp RFResidualKriging CoordMLP CoordCovMLP TrendCoordMLP DeepKrigingPaperCoordsOnly DeepKrigingPaper TrendDeepKrigingPaper Diffusion FlowMatching GeoCLIPOnly SatCLIPMLP TabPFN TabICL"
mkdir -p cluster_logs
for ds in $DS; do for m in $MODELS; do
  ls results_tuned/$ds/tuning/${m}__*.json >/dev/null 2>&1 && continue
  qsub -terse -t 1-20 -N tc_${ds}_$m -o cluster_logs -l h_rt=168:00:00 cluster/tune_cfg.sh $ds $m
  qsub -terse -hold_jid tc_${ds}_$m -N tf_${ds}_$m -o cluster_logs -l h_rt=96:00:00 cluster/tune_final.sh $ds $m
done; done

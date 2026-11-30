#!/bin/bash
# Public copy: datasets run during development but not reported in the paper are removed from the lists.
# Submit the models added during development: gradient boosting, NN-GLS and the neural process on every
# dataset (defaults), their equal-budget tuning on the ten competition leaderboards and on a dataset not reported in the paper (the line that
# submitted the field-level diffusion model, which is not reported, is removed). usage (as run, from the working copy): bash cluster/submit_new_models.sh
cd "$(dirname "$0")/.."
mkdir -p cluster_logs
NEW="GradientBoosting NNGLS NeuralProcess"
for ds in sic97 sic2004 sic2004e heaton kaust1a1 kaust1a2 kaust3a1z1 kaust3a1z2 kaust3a2z1 kaust3a2z2; do
  for m in $NEW; do qsub -terse -N dr_${ds}_$m -o cluster_logs cluster/default_run.sh $ds $m; sleep 0.2; done
done
for ds in sic97 sic2004 sic2004e heaton kaust1a1 kaust1a2 kaust3a1z1 kaust3a1z2 kaust3a2z1 kaust3a2z2; do
  for m in $NEW; do
    ls results_tuned/$ds/tuning/${m}__*.json >/dev/null 2>&1 && continue
    qsub -terse -t 1-20 -N tc_${ds}_$m -o cluster_logs -l h_rt=168:00:00 -v LARGE=1000000000 cluster/tune_cfg.sh $ds $m; sleep 0.2
    qsub -terse -hold_jid tc_${ds}_$m -N tf_${ds}_$m -o cluster_logs -l h_rt=96:00:00 -v LARGE=1000000000 cluster/tune_final.sh $ds $m; sleep 0.2
  done
done

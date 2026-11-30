#!/bin/bash -i
# KAUST1 twelve fields: fast predictors first, without stopping running jobs. Submits, for G5-G15, the
# methods whose tuning finished within ~1 h on G1 (IDW, LinearTrend, ordinary/regression/universal kriging, GP, random forest,
# RF residual kriging, gradient boosting, Vecchia GP): default run + 20-configuration tuning + final, exactly as
# cluster/submit_fullinfo.sh does, but at priority 0 (all other geostat jobs are at -100) and past the 94-job wait.
# Skips anything done or already queued; submit_fullinfo.sh (called later by k21b_submit.sh) now skips queued ones too.
export PATH=$HOME/geo_setup/qsub_cap:$PATH QSUB_PRIO=0 QSUB_MAX=100000
cd $HOME/geo_setup/k21b
FAST="IDW LinearTrend OrdinaryKriging RegressionKriging UniversalKriging GaussianProcess RandomForest RFResidualKriging GradientBoosting VecchiaGP"
for ds in kaust21g05 kaust21g06 kaust21g07 kaust21g09 kaust21g10 kaust21g12 kaust21g13 kaust21g14 kaust21g15; do
  for m in $FAST; do
    if ! ls results2/$ds/cache/${m}__*.csv >/dev/null 2>&1 && ! qstat -j dr_${ds}_$m >/dev/null 2>&1; then
      echo "$ds $m dr $(qsub -terse -N dr_${ds}_$m -o cluster_logs cluster/default_run.sh $ds $m)"; sleep 0.2
    fi
    if ! ls results_tuned/$ds/tuning/${m}__*.json >/dev/null 2>&1 && ! qstat -j tc_${ds}_$m >/dev/null 2>&1 && ! qstat -j tf_${ds}_$m >/dev/null 2>&1; then
      echo "$ds $m tc $(qsub -terse -t 1-20 -N tc_${ds}_$m -o cluster_logs -l h_rt=168:00:00 -v LARGE=1000000000 cluster/tune_cfg.sh $ds $m)"; sleep 0.2
      echo "$ds $m tf $(qsub -terse -hold_jid tc_${ds}_$m -N tf_${ds}_$m -o cluster_logs -l h_rt=96:00:00 -v LARGE=1000000000 cluster/tune_final.sh $ds $m)"; sleep 0.2
    fi
  done
done
echo "done $(date '+%F %T %Z')"

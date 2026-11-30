#!/bin/bash
# KAUST1 twelve new 1b fields: full deepspat tuning, as on G3/G8/G11/G16.
# For each key, waits until both learning-rate runs (blind choice, inner CV of the default configuration at x0.1 and x0.03,
# results_tuned_lr<rate>/<key> in the worktree k21b) have their record, takes the rate with the lower finite inner score
# (x0.1 if neither is finite or on a tie), then submits the 20 configuration tasks (CPU, 16 cores, h_rt 20 h = the 20-hour cap)
# and the held final (placeholders for capped configurations, selection by inner CV, refit, test predictions) into
# results_dspilot/<key> of the worktree k21b_ds. Log: jobs.txt here. Loops every 10 minutes until all twelve are submitted.
export PATH=$HOME/geo_setup/qsub_cap:/opt/sge/bin/lx-amd64:$PATH
W=$HOME/geo_setup/k21b; H=$HOME/geo_setup/ds_k21b
KEYS="kaust21g01 kaust21g02 kaust21g04 kaust21g05 kaust21g06 kaust21g07 kaust21g09 kaust21g10 kaust21g12 kaust21g13 kaust21g14 kaust21g15"
cd $H
while true; do
  left=0
  for k in $KEYS; do
    grep -q "^$k " jobs.txt 2>/dev/null && continue
    a=$W/results_tuned_lr0.1/$k/tuning/DeepSpat__holdout_0_0.json; b=$W/results_tuned_lr0.03/$k/tuning/DeepSpat__holdout_0_0.json
    if [ ! -f $a ] || [ ! -f $b ]; then left=1; continue; fi
    lr=$(python3 -I -c "
import json, math, sys
s = {r: json.load(open(p))['scores'][0] for r, p in (('0.1', sys.argv[1]), ('0.03', sys.argv[2]))}
f = {r: v for r, v in s.items() if isinstance(v, (int, float)) and math.isfinite(v)}
print('0.03' if '0.03' in f and ('0.1' not in f or f['0.03'] < f['0.1']) else '0.1')" $a $b)
    arr=$(qsub -terse -t 1-20 -N dsc_$k -l h_rt=20:00:00 -v DS_LR_SCALE=$lr $H/ds_cpu.sh $k | cut -d. -f1); sleep 1
    fin=$(qsub -terse -hold_jid dsc_$k -N dsf_$k -v DS_LR_SCALE=$lr $H/ds_cpu.sh $k); sleep 1
    echo "$k lr=$lr array=$arr final=$fin submitted $(date '+%F %T %Z')" >> jobs.txt
  done
  [ $left = 0 ] && { echo "all submitted $(date '+%F %T %Z')" >> jobs.txt; exit 0; }
  sleep 600
done

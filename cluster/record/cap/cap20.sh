#!/bin/bash
# 20-hour cap per tuning configuration: any running tuning task (tc_<ds>_<model>[_<RESULTS>], one
# configuration per array task) that has run longer than CAP hours is recorded as "not completed" (placeholder partial json,
# score Infinity, excluded from selection, as for MODIS DeepKriging-P config 18) and then deleted, so the held final refit
# (tf_) starts with the best of the completed configurations. The placeholder is written BEFORE the qdel.
# usage: cap20.sh [--dry-run]     loops every 10 min; log ~/geo_setup/cap20.log
REPO=${GEO_REPO}
CAP=${CAP:-20}; DRY=0; [ "$1" = "--dry-run" ] && DRY=1
while true; do
  now=$(date +%s)
  qstat -u $USER -s r -r | awk '/^ *[0-9]+ /{id=$1; d=$6; t=$7; task=$NF} /Full jobname/{print id, task, d, t, $3}' |
  while read id task d t name; do
    [[ $name == tc_* ]] || continue
    [[ $task =~ ^[0-9]+$ ]] || continue
    start=$(date -d "$(echo $d | awk -F/ '{print $3"-"$1"-"$2}') $t" +%s)
    hrs=$(( (now - start) / 3600 ))
    [ $hrs -ge $CAP ] || continue
    rest=${name#tc_}; ds=${rest%%_*}; rest=${rest#*_}; model=${rest%%_*}
    res=results_tuned; [[ $rest == *_results_tuned* ]] && res=results_tuned${rest#*_results_tuned}
    cfg=$((task - 1))
    R=$REPO; [[ $ds =~ ^kaust21g(01|02|04|05|06|07|09|10|12|13|14|15)$ ]] && R=$HOME/geo_setup/k21b  # twelve new KAUST1 fields (2026-11-20)
    f=$R/$res/$ds/tuning/partial/${model}__holdout_0_0/$cfg.json
    if [ -f "$f" ]; then echo "$(date '+%F %T') $name task $task: partial exists, not touched" >> ~/geo_setup/cap20.log; continue; fi
    msg="not completed: configuration $cfg stopped after $hrs h (task $id.$task, 20-hour cap per configuration, ; excluded from selection"
    if [ $DRY = 1 ]; then echo "DRY $name task $task cfg $cfg running ${hrs}h -> $f"; continue; fi
    mkdir -p "$(dirname "$f")"
    printf '[Infinity, "%s"]\n' "$msg" > "$f.tmp" && mv "$f.tmp" "$f"
    qdel $id -t $task >/dev/null 2>&1
    echo "$(date '+%F %T') capped $name task $task (cfg $cfg) after ${hrs}h: placeholder $f, qdel rc=$?" >> ~/geo_setup/cap20.log
  done
  [ $DRY = 1 ] && exit 0
  sleep 600
done

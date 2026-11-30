#!/bin/bash -i
# KAUST1 runs, continued from submit_fullinfo_queue4.sh (kaust21ng1 already submitted) with the author's 50-job limit
# (2026-11-12): every qsub goes through ~/geo_setup/qsub_cap/qsub, which waits while 50 or more jobs are queued.
export MAXJOBS=50
export PATH=$HOME/geo_setup/qsub_cap:$PATH
cd ${GEO_REPO}
source cluster/common.sh >/dev/null 2>&1
export PATH=$HOME/geo_setup/qsub_cap:$PATH
B=${GEO_BACKUP:-$HOME/geo_backup}
for ds in kaust21ng2 kaust21g03 kaust21g08 kaust21g11 kaust21g16; do
  echo "$(date '+%F %T') submitting $ds (qsub $(command -v qsub))"
  bash cluster/submit_fullinfo.sh $ds > $B/submit_$ds.out 2>&1
  echo "$(date '+%F %T') $ds: $(grep -cE '^[0-9]+' $B/submit_$ds.out) job ids, $(grep -oE '^[0-9]+' $B/submit_$ds.out | sort -n | sed -n '1p;$p' | tr '\n' ' ')"
done
K="kaust21ng1 kaust21ng2 kaust21g03 kaust21g08 kaust21g11 kaust21g16"
echo "$(date '+%F %T') submitting blind choices"
CTX_DS="$K" DS_LARGE="$K" DS_SMALL= bash cluster/submit_blindchoices.sh ctx deepspat > $B/submit_k21_blind.out 2>&1
echo "$(date '+%F %T') blind choices: $(grep -cE '^[0-9]+' $B/submit_k21_blind.out) job ids, $(grep -oE '^[0-9]+' $B/submit_k21_blind.out | sort -n | sed -n '1p;$p' | tr '\n' ' ')"
echo "$(date '+%F %T') all submitted"

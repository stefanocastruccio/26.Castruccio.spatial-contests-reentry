#!/bin/bash -i
# KAUST 2021 (2a first, then the four 1b fields), then the blind-choice runs on them, within the 100-job cap.
cd ${GEO_REPO}
source cluster/common.sh >/dev/null 2>&1
B=${GEO_BACKUP:-$HOME/geo_backup}
njobs() { qstat -u $USER | awk 'NR>2{print $1}' | sort -u | wc -l; }
for ds in kaust21ng1 kaust21ng2 kaust21g03 kaust21g08 kaust21g11 kaust21g16; do
  need=80
  while [ $(( $(njobs) + need )) -gt 98 ]; do sleep 300; done
  echo "$(date '+%F %T') submitting $ds"
  bash cluster/submit_fullinfo.sh $ds > $B/submit_$ds.out 2>&1
  echo "$(date '+%F %T') $ds: $(grep -cE '^[0-9]+' $B/submit_$ds.out) job ids, $(grep -oE '^[0-9]+' $B/submit_$ds.out | sort -n | sed -n '1p;$p' | tr '\n' ' ')"
  sleep 60
done
K="kaust21ng1 kaust21ng2 kaust21g03 kaust21g08 kaust21g11 kaust21g16"
while [ $(( $(njobs) + 40 )) -gt 98 ]; do sleep 300; done
echo "$(date '+%F %T') submitting blind choices"
CTX_DS="$K" DS_LARGE="$K" DS_SMALL= bash cluster/submit_blindchoices.sh ctx deepspat > $B/submit_k21_blind.out 2>&1
echo "$(date '+%F %T') blind choices: $(grep -cE '^[0-9]+' $B/submit_k21_blind.out) job ids, $(grep -oE '^[0-9]+' $B/submit_k21_blind.out | sort -n | sed -n '1p;$p' | tr '\n' ' ')"
echo "$(date '+%F %T') all submitted"

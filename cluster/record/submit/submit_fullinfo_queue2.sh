#!/bin/bash -i
# Feed the full-information datasets into the queue without exceeding the 100-job per-user cap.
# Each dataset submits ~82-88 jobs; wait until (current jobs + need) <= 98.
cd ${GEO_REPO}
source cluster/common.sh >/dev/null 2>&1
for ds in kaust3a2z1f kaust3a2z2f; do
  need=80   # about 78 jobs per KAUST set since while [ $(( $(qstat -u $USER | awk 'NR>2{print $1}' | sort -u | wc -l) + need )) -gt 98 ]; do sleep 300; done
  echo "$(date '+%F %T') submitting $ds"
  bash cluster/submit_fullinfo.sh $ds > ${GEO_BACKUP:-$HOME/geo_backup}/submit_$ds.out 2>&1
  echo "$(date '+%F %T') $ds: $(grep -cE '^[0-9]+' ${GEO_BACKUP:-$HOME/geo_backup}/submit_$ds.out) job ids"
  sleep 60
done
echo "$(date '+%F %T') all submitted"

#!/bin/bash
# for each monthly precipitation job, wait until its pending month is written
# for all three regions, then qdel it, delete the next monthly CDS request it just queued, and resubmit the same years
# with the yearly-request downloader. Jobs are handled independently.
export PATH=/opt/sge/bin/lx-amd64:$PATH KRB5CCNAME=FILE:<KRB5_CCACHE> LD_LIBRARY_PATH=<PYTHON_PREFIX>/lib
C=<SETUP>/cerra; L=$C/switch_to_yearly.log; Q=<SETUP>/qsub_cap/qsub; cd $C
D=<REPO>/data/cerra/precip_history_1985_2014
switch() {  # job log pendY pendM nextY nextM -- submit args...
  local J=$1 LOG=$2 PY=$3 PM=$4 NY=$5 NM=$6; shift 7
  echo "$(date '+%F %T') job $J: waiting for $PY-$PM" >> $L
  until grep -q "^$PY $PM pyrenees" $LOG; do
    qstat -u <USER> | grep -q "^ *$J " || { echo "$(date '+%F %T') job $J gone before $PY-$PM; not switching" >> $L; return; }
    sleep 20
  done
  echo "$(date '+%F %T') job $J: $PY-$PM written; switching" >> $L
  qdel $J >> $L 2>&1; sleep 20
  for i in 1 2 3; do <SETUP>/cerraenv/bin/python cds_delete_match.py $NY $NM 15 >> $L 2>&1; sleep 30; done
  $Q -o $C/precip_yearly_$PY.log "$@" >> $L 2>&1
  echo "$(date '+%F %T') job $J replaced: $*" >> $L
}
switch <JOB2> $C/precip_1985_2014.log 1985 02 1985 03 -- $C/precip_yearly.sh 1985 1992 $D &
switch <JOB3> $C/precip_1993_2000.log 1993 01 1993 02 -- $C/precip_yearly.sh 1993 2000 $D &
switch <JOB4> $C/precip_2001_2009.log 2001 01 2001 02 -- $C/precip_yearly.sh 2001 2009 $D &
switch <JOB5> $C/precip_2010_2019.log 2010 01 2010 02 -- $C/precip_yearly4.sh &
wait; echo "$(date '+%F %T') all switches handled" >> $L

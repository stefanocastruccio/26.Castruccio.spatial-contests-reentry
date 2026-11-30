#!/bin/bash
# restart the 1985-2014 precipitation job with the extra crops (Carpathians, Pyrenees)
# right after its first month is written, so only the just-submitted next request is given up.
export PATH=/opt/sge/bin/lx-amd64:$PATH KRB5CCNAME=FILE:<KRB5_CCACHE> LD_LIBRARY_PATH=<PYTHON_PREFIX>/lib
D=<REPO>/data/cerra/precip_history_1985_2014
L=<SETUP>/cerra/restart_precip.log; cd <SETUP>/cerra
echo "$(date '+%F %T') waiting for the first month of job <JOB1>" >> $L
until [ "$(ls $D/tp_*.nc 2>/dev/null | wc -l)" -ge 1 ]; do
  qstat -u <USER> | grep -q '^ *<JOB1> ' || { echo "$(date '+%F %T') job <JOB1> gone before first month; not restarting" >> $L; exit 1; }
  sleep 15
done
echo "$(date '+%F %T') first month written: $(ls $D)" >> $L
qdel <JOB1> >> $L 2>&1; sleep 10
<SETUP>/cerraenv/bin/python cds_delete_new.py 10 >> $L 2>&1
<SETUP>/qsub_cap/qsub <SETUP>/cerra/precip_1985_2014.sh >> $L 2>&1
echo "$(date '+%F %T') restarted with EXTRA_REGIONS" >> $L

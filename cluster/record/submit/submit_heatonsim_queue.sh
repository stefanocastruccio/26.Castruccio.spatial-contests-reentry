#!/bin/bash -i
# heatonsim defaults + tuning (adapted copy of submit_fullinfo.sh), then the variant runs; priority -300 (below KAUST1).
export QSUB_PRIO=-300
cd ${GEO_REPO}
source cluster/common.sh >/dev/null 2>&1
export PATH=$HOME/geo_setup/qsub_cap:$PATH
B=${GEO_BACKUP:-$HOME/geo_backup}
echo "$(date '+%F %T') submitting heatonsim (qsub $(command -v qsub))"
bash $HOME/geo_setup/submit_heatonsim.sh heatonsim > $B/submit_heatonsim.out 2>&1
echo "$(date '+%F %T') heatonsim: $(grep -cE '^[0-9]+' $B/submit_heatonsim.out) job ids, $(grep -oE '^[0-9]+' $B/submit_heatonsim.out | sort -n | sed -n '1p;$p' | tr '\n' ' ')"
CTX_DS=heatonsim DS_LARGE=heatonsim DS_SMALL= bash cluster/submit_blindchoices.sh ctx deepspat > $B/submit_heatonsim_blind.out 2>&1
echo "$(date '+%F %T') heatonsim variants: $(grep -cE '^[0-9]+' $B/submit_heatonsim_blind.out) job ids, $(grep -oE '^[0-9]+' $B/submit_heatonsim_blind.out | sort -n | sed -n '1p;$p' | tr '\n' ' ')"
echo "$(date '+%F %T') all submitted"

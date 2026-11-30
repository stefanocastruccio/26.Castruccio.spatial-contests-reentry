#!/bin/bash -i
# KAUST1: the twelve other 1b fields (G1, G2, G4-G7, G9, G10, G12-G15).
# Every method exactly as on G3/G8/G11/G16 (cluster/submit_fullinfo.sh + cluster/submit_blindchoices.sh, as in
# submit_fullinfo_queue5.sh), run from the worktree ~/geo_setup/k21b = main 13845887 with only models.K21 extended and the
# cluster scripts pointed at the worktree. Differences, all routing only: GCN/GCNLabel go to the GPU pool ~/geo_setup/gcn_k21b;
# DeepSpat's tuned entry comes from the learning-rate runs (on CPU, 16 cores) and the full deepspat tuning
# (~/geo_setup/ds_k21b/submit_when_lr.sh). Every qsub goes through ~/geo_setup/qsub_cap/qsub (waits at 94 jobs; plain "long"
# jobs off the reserved nodes, a node-share script keeps them <= 50%). 20-hour cap per configuration: cap20.sh (knows this worktree).
W=$HOME/geo_setup/k21b; B=$HOME/geo_setup/k21b_submit
mkdir -p $B
cd $W
source cluster/common.sh >/dev/null 2>&1
cd $W
export PATH=$HOME/geo_setup/qsub_cap:$PATH
K="kaust21g12 kaust21g13 kaust21g14 kaust21g15"  # resume after host exit 2026-11-22 07:42 EST (g01-g10 done; g12 cut after 12 jobs)
echo "$(date '+%F %T') start; qsub=$(command -v qsub); TabPFN token present: $([ -n "$TABPFN_TOKEN" ] && echo yes || echo NO)"
for ds in $K; do
  echo "$(date '+%F %T') submitting $ds"
  bash cluster/submit_fullinfo.sh $ds > $B/submit_$ds.out 2>&1
  CTX_DS="$ds" bash cluster/submit_blindchoices.sh ctx > $B/ctx_$ds.out 2>&1
  echo "$(date '+%F %T') $ds: $(grep -cE '^[0-9]+' $B/submit_$ds.out) + $(grep -cE '^[0-9]+' $B/ctx_$ds.out) job ids"
done
echo "$(date '+%F %T') all submitted"

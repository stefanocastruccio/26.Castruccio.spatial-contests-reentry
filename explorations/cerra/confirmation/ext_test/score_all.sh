#!/bin/bash
#$ -q long
#$ -pe smp 16
#$ -l h_rt=43200
#$ -j y
# Scoring of the confirmation test (DESIGN.md sections 3-5, Deviation D3). Run only after predictions_sha256.txt is committed.
# Verifies every prediction checksum, then: design block bootstrap (fair CRPS and CRPS=qs), primary day-level bootstrap
# (CRPS=qs), per-cell scores for the figure. Log: out/score_all.log
R=<REPO>
module load conda >/dev/null 2>&1; source activate <CONDA_ENV> 2>/dev/null || conda activate <CONDA_ENV>
cd $R/ext_test; export PRECIP_DIR=$R/data/links/alps_2017_2025 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${NSLOTS:-16}
{ git -C $R log -1 --format='manifest commit %h %s' -- ext_test/predictions_sha256.txt
  python3 manifest.py verify || exit 1
  for c in "" "CRPS=qs"; do echo "== $c score_ext.py"; env $c python3 score_ext.py || exit 2; done
  echo "== CRPS=qs score_ext_days.py"; CRPS=qs python3 score_ext_days.py || exit 3
  echo "== percell.py"; mkdir -p out/fig_day; python3 percell.py || exit 4
  echo "end ok"; } > out/score_all.log 2>&1
echo "end rc=$?"

#!/bin/bash
# Write SHA-256 checksums of the data and of the stored results.
#   bash tools/make_checksums.sh                -> CHECKSUMS.sha256 (files in this repository needed for L0/L1)
#   bash tools/make_checksums.sh large ROOT     -> CHECKSUMS_large_predictions.sha256: per-location predictions on MODIS, its
#                                                  simulated version and KAUST under ROOT/results2, ROOT/results_tuned and
#                                                  ROOT/results_tuned_ctxrandom (not in git; downloads of release v1.0), paths relative to ROOT
# Verify with:  sha256sum -c --quiet CHECKSUMS.sha256   (make checksums)
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
if [ "${1:-}" = large ]; then
  ROOT=${2:?usage: make_checksums.sh large ROOT}
  ( cd "$ROOT" && find results2 results_tuned results_tuned_ctxrandom -path '*/cache/*.csv' \
      \( -path '*/heaton/*' -o -path '*/heatonsim/*' -o -path '*/kaust*' \) -type f | sort | xargs sha256sum ) > CHECKSUMS_large_predictions.sha256
  echo "CHECKSUMS_large_predictions.sha256: $(wc -l < CHECKSUMS_large_predictions.sha256) files"
  exit 0
fi
{
  find data -type f ! -path 'data/weights/*' ! -name '*.pyc'
  find explorations -type f ! -name '*.pyc'
  find paper/tables/blocks -type f
  ls paper/tables/*.csv
  find results2 results_tuned results_best results_bestof results_archive results_testday results_alternatives results_tuned_lr1 \
       results_tuned_ctxrandom results_tuned_lr0.1 results_tuned_lr0.03 results_dspilot results_timing -type f \
       ! -name '*.log' \
       ! -name 'cv_predictions*.csv' ! -name '.gitignore'
} | sort | comm -12 - <(git ls-files | sort) | xargs sha256sum > CHECKSUMS.sha256   # only files tracked by git
echo "CHECKSUMS.sha256: $(wc -l < CHECKSUMS.sha256) files"

#!/bin/bash
# Pack the per-location predictions that are too large for git (MODIS, its simulated version and KAUST; default, tuned and
# random-context configurations) into parts of at most 1.9 GB, the downloads of release v1.0 on the repository page.
#   usage: bash tools/pack_predictions.sh ROOT OUTDIR
# ROOT holds results2/, results_tuned/ and results_tuned_ctxrandom/ with complete caches, and must match
# CHECKSUMS_large_predictions.sha256 (checked first). Restore, from a directory that will become ROOT (e.g. this repository):
#   cat predictions.tar.gz.part-* | tar -xzf -
#   sha256sum -c --quiet CHECKSUMS_large_predictions.sha256
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
ROOT=${1:?ROOT}; OUT=${2:?OUTDIR}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
cd "$ROOT"
sha256sum -c --quiet "$REPO/CHECKSUMS_large_predictions.sha256"
awk '{print $2}' "$REPO/CHECKSUMS_large_predictions.sha256" > "$OUT/files.txt"
tar -czf - -T "$OUT/files.txt" | split -b 1900M -d - "$OUT/predictions.tar.gz.part-"
rm "$OUT/files.txt"
( cd "$OUT" && sha256sum predictions.tar.gz.part-* > predictions_parts.sha256 && ls -la )

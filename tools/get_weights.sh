#!/bin/bash
# Download the two pretrained weight files the code loads from data/weights/ (not redistributed here), and check them
# against the copies used in the study. TabICL, GeoCLIP and TabPFN-3.5 download their own weights at first use
# (TabPFN-3.5 needs TABPFN_TOKEN in the environment; see README.md).
#   TabPFN v2 regressor : https://huggingface.co/Prior-Labs/TabPFN-v2-reg (Prior Labs License 1.1)
#   SatCLIP ResNet50-L40: https://huggingface.co/microsoft/SatCLIP-ResNet50-L40 (MIT)
# usage: bash tools/get_weights.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/weights
curl -L --fail -o data/weights/tabpfn-v2-regressor.ckpt \
  https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/tabpfn-v2-regressor.ckpt
curl -L --fail -o data/weights/satclip-resnet50-l40.ckpt \
  https://huggingface.co/microsoft/SatCLIP-ResNet50-L40/resolve/main/satclip-resnet50-l40.ckpt
sha256sum -c - <<'SUMS'
2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736  data/weights/tabpfn-v2-regressor.ckpt
50df6453c20ce82b51ceba89811dcf1a21e7fa9d625cbc630f4cdcc4fc0de53a  data/weights/satclip-resnet50-l40.ckpt
SUMS

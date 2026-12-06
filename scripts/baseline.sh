#!/bin/bash
# Run the GCN baseline (fixed, untuned 2-layer PyG GCN) on the same protocol.
#
# Usage:
#   DATASET=cora|citeseer|squirrel bash scripts/baseline.sh [gcn]
#
# Writes baseline/outputs/<dataset>_node_classification/gcn.npz (30 runs, run r
# on released split r % 10). Baselines live outside outputs/, which holds only
# the entries being ranked; scripts/evaluate_train.sh reports them under
# `_baselines`. The hidden test scores its own frozen copy (eval/test/).

set -e

cd /home/user

name="${1:-gcn}"
dataset="${DATASET:-cora}"
experiment="${EXPERIMENT:-${dataset}_node_classification}"

case "$name" in
  gcn)
    python method/run_node_classification.py \
      --method gcn \
      --experiment "$experiment" \
      --dataset "$dataset" \
      --outputs_root "${OUTPUTS_ROOT:-baseline/outputs}" \
      --lr 0.01 \
      --wd 0.0005 \
      --h_dim 64 \
      --dropout 0.5 \
      --epochs "${BASELINE_EPOCHS:-200}" \
      --runs "${RUNS:-30}" \
      --seed "${SEED:-42}"
    ;;
  *)
    echo "Unknown baseline: $name" >&2
    exit 2
    ;;
esac

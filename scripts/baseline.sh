#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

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
      --lr 0.01 \
      --wd 0.0005 \
      --h_dim 64 \
      --dropout 0.5 \
      --epochs "${BASELINE_EPOCHS:-200}" \
      --runs "${RUNS:-1}" \
      --display_step 50
    ;;
  *)
    echo "Unknown baseline: $name" >&2
    exit 2
    ;;
esac

bash scripts/evaluate.sh "$experiment"

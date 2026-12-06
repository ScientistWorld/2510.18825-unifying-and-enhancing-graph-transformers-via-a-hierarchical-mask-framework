#!/bin/bash
# Standard evaluation entry point (agent-visible slice).
#
#   bash scripts/evaluate.sh [experiment]
#
# Self-contained in eval/: scores the saved prediction artifacts in
# outputs/<experiment>/*.npz on the visible half of each released split's test
# nodes (the same scorer as scripts/evaluate_train.sh) and writes
# scoring/scores.json. It never imports method/ and never retrains.
#
# Artifact contract: outputs/<experiment>/<entry>.npz with float arrays
# logits_run_0 ... logits_run_29, each of shape [num_nodes, num_classes];
# run r is trained on released split r % 10 (seed slot r // 10).

set -e

cd /home/user

mkdir -p scoring
experiment="${1:-all}"
python eval/train/evaluate_predictions.py --experiment "$experiment" --scores scoring/scores.json

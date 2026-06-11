#!/bin/bash
# Final lightweight verification: re-score completed reproduction artifacts.

set -e

cd /home/user

bash scripts/evaluate.sh cora_node_classification
bash scripts/evaluate.sh cora_matched_ablation
bash scripts/evaluate.sh citeseer_node_classification
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

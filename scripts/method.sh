#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

experiment="${EXPERIMENT:-cora_node_classification}"
variant="${VARIANT:-full}"

python method/run_node_classification.py \
  --method m3dphormer \
  --experiment "$experiment" \
  --dataset cora \
  --variant "$variant" \
  --lr 0.001 \
  --wd 0.0001 \
  --h_dim 128 \
  --layers 3 \
  --n_head 2 \
  --dropout 0.5 \
  --attn_dropout 0.3 \
  --norm_type rms \
  --norm_pos pre \
  --local_type GAT \
  --num_clusters 128 \
  --use_res \
  --epochs "${EPOCHS:-200}" \
  --runs "${RUNS:-1}" \
  --display_step 50 \
  --split random

bash scripts/evaluate.sh "$experiment"

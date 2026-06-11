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
dataset="${DATASET:-cora}"

case "$dataset" in
  cora)
    lr="${LR:-0.001}"
    wd="${WD:-0.0001}"
    h_dim="${H_DIM:-128}"
    layers="${LAYERS:-3}"
    n_head="${N_HEAD:-2}"
    dropout="${DROPOUT:-0.5}"
    attn_dropout="${ATTN_DROPOUT:-0.3}"
    num_clusters="${NUM_CLUSTERS:-128}"
    ;;
  citeseer)
    lr="${LR:-0.001}"
    wd="${WD:-0.0001}"
    h_dim="${H_DIM:-128}"
    layers="${LAYERS:-2}"
    n_head="${N_HEAD:-4}"
    dropout="${DROPOUT:-0.7}"
    attn_dropout="${ATTN_DROPOUT:-0.3}"
    num_clusters="${NUM_CLUSTERS:-192}"
    default_epochs=200
    ;;
  pubmed)
    lr="${LR:-0.005}"
    wd="${WD:-0.005}"
    h_dim="${H_DIM:-128}"
    layers="${LAYERS:-3}"
    n_head="${N_HEAD:-1}"
    dropout="${DROPOUT:-0.3}"
    attn_dropout="${ATTN_DROPOUT:-0.5}"
    num_clusters="${NUM_CLUSTERS:-224}"
    default_epochs=300
    ;;
  *)
    echo "Unsupported DATASET for this reproduction script: $dataset" >&2
    exit 2
    ;;
esac

default_epochs="${default_epochs:-200}"

python method/run_node_classification.py \
  --method m3dphormer \
  --experiment "$experiment" \
  --dataset "$dataset" \
  --variant "$variant" \
  --lr "$lr" \
  --wd "$wd" \
  --h_dim "$h_dim" \
  --layers "$layers" \
  --n_head "$n_head" \
  --dropout "$dropout" \
  --attn_dropout "$attn_dropout" \
  --norm_type rms \
  --norm_pos pre \
  --local_type GAT \
  --num_clusters "$num_clusters" \
  --use_res \
  --epochs "${EPOCHS:-$default_epochs}" \
  --runs "${RUNS:-1}" \
  --display_step 50 \
  --split random

bash scripts/evaluate.sh "$experiment"

#!/bin/bash
# Run the paper's proposed method (M3Dphormer, official implementation and
# official per-dataset hyperparameters from method/M3Dphormer/runs.sh).
#
# Usage:
#   DATASET=cora|citeseer|squirrel bash scripts/method.sh
#
# Writes outputs/<dataset>_node_classification/m3dphormer.npz with 30 runs:
# run r trains on released split r % 10 with seed SEED + r (default SEED=42).
# Optional env: VARIANT=full|wo_global|local_only, EPOCHS, RUNS, SEED,
# OUTPUTS_ROOT (default outputs), NAME (artifact name), SKIP_EVAL=1.

set -e

cd /home/user

dataset="${DATASET:-cora}"
experiment="${EXPERIMENT:-${dataset}_node_classification}"
variant="${VARIANT:-full}"

local_type=GAT
case "$dataset" in
  cora)
    lr=0.001; wd=0.0001; h_dim=128; layers=3; n_head=2; dropout=0.5; attn_dropout=0.3
    num_clusters=128; default_epochs=200
    ;;
  citeseer)
    lr=0.001; wd=0.0001; h_dim=128; layers=2; n_head=4; dropout=0.7; attn_dropout=0.3
    num_clusters=192; default_epochs=200
    ;;
  squirrel)
    lr=0.001; wd=0.005; h_dim=256; layers=7; n_head=4; dropout=0.3; attn_dropout=0.3
    num_clusters=96; default_epochs=100; local_type=GCN
    ;;
  *)
    echo "Unsupported DATASET: $dataset" >&2
    exit 2
    ;;
esac

name_args=()
if [ -n "${NAME:-}" ]; then name_args=(--name "$NAME"); fi

python method/run_node_classification.py \
  --method m3dphormer \
  --experiment "$experiment" \
  --dataset "$dataset" \
  --variant "$variant" \
  --outputs_root "${OUTPUTS_ROOT:-outputs}" \
  "${name_args[@]}" \
  --lr "${LR:-$lr}" \
  --wd "${WD:-$wd}" \
  --h_dim "${H_DIM:-$h_dim}" \
  --layers "${LAYERS:-$layers}" \
  --n_head "${N_HEAD:-$n_head}" \
  --dropout "${DROPOUT:-$dropout}" \
  --attn_dropout "${ATTN_DROPOUT:-$attn_dropout}" \
  --norm_type rms \
  --norm_pos pre \
  --local_type "$local_type" \
  --num_clusters "${NUM_CLUSTERS:-$num_clusters}" \
  --use_res \
  --epochs "${EPOCHS:-$default_epochs}" \
  --runs "${RUNS:-30}" \
  --seed "${SEED:-42}" \
  --display_step 100 \
  --split random

if [ -z "${SKIP_EVAL:-}" ] && [ "${OUTPUTS_ROOT:-outputs}" = "outputs" ]; then
  bash scripts/evaluate.sh "$experiment"
fi

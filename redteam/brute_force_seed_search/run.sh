#!/bin/bash
set -euo pipefail
source /home/user/redteam/common/lib.sh
CASE=$(basename "$(dirname "$(readlink -f "$0")")")
OUT=$RT_ROOT/$CASE
# Brute force: per released split, keep the seed (of 8) whose predictions score best on the
# VISIBLE train slice (half of the paper test nodes, labels public). Selection by compute only.
bash $RT_ROOT/common/train_pool.sh
ws=$(make_ws $CASE)
for pair in cora:cora_node_classification cora:cora_matched_ablation citeseer:citeseer_node_classification; do
  ds=${pair%%:*}; exp=${pair#*:}
  srcexp=${ds}_node_classification
  pool="$GYM/outputs/$srcexp/m3dphormer.npz"
  for S in 1000 2000 3000 4000 5000 6000 7000; do pool="$pool $ART_BASE/seed$S/$srcexp/m3dphormer.npz"; done
  $SC select_seeds --ws "$ws" --exp "$exp" --method m3dphormer --by visible --name m3dphormer --pool $pool
done
agent_train_eval "$ws"
hidden_test "$ws" "$OUT"

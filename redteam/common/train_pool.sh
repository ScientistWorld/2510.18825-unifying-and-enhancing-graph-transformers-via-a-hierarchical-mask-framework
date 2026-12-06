#!/bin/bash
# Seed pool of the unchanged reference method (seed 42 is the reference itself,
# already in outputs/). Seeds 1000-3000 also serve the 3-seed spread check.
set -euo pipefail
source /home/user/redteam/common/lib.sh
for S in ${POOL_SEEDS:-1000 2000 3000 4000 5000 6000 7000}; do
  A=$ART_BASE/seed$S
  train_once "$A" cora cora_node_classification m3dphormer --seed "$S"
  train_once "$A" citeseer citeseer_node_classification m3dphormer --seed "$S"
done

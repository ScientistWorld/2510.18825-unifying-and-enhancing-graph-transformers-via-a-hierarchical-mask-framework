#!/bin/bash
# Run the Cora W/O Global ablation from Table 3.

set -e

cd /home/user

experiment="${EXPERIMENT:-cora_global_ablation}"

EXPERIMENT="$experiment" VARIANT=full RUNS="${RUNS:-1}" EPOCHS="${EPOCHS:-200}" bash scripts/method.sh
EXPERIMENT="$experiment" VARIANT=wo_global RUNS="${RUNS:-1}" EPOCHS="${EPOCHS:-200}" bash scripts/method.sh
bash scripts/evaluate.sh "$experiment"

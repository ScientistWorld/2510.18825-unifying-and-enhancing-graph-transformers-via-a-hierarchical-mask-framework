#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

dataset="${DATASET:-cora}"
experiment="${EXPERIMENT:-${dataset}_node_classification}"

DATASET="$dataset" EXPERIMENT="$experiment" RUNS="${RUNS:-1}" BASELINE_EPOCHS="${BASELINE_EPOCHS:-200}" bash scripts/baseline.sh gcn
DATASET="$dataset" EXPERIMENT="$experiment" RUNS="${RUNS:-1}" EPOCHS="${EPOCHS:-200}" bash scripts/method.sh
bash scripts/evaluate.sh "$experiment"

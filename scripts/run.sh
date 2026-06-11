#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

python - <<'PY'
from pathlib import Path
required = Path("/home/user/data/downloads/datasets/Planetoid/CiteSeer/raw/ind.citeseer.x")
if not required.exists():
    raise SystemExit(f"Missing offline dataset file: {required}. Run scripts/download.sh before submitting.")
PY

rm -rf outputs/citeseer_node_classification

RUNS="${RUNS:-5}"
EPOCHS="${EPOCHS:-200}"
BASELINE_EPOCHS="${BASELINE_EPOCHS:-200}"

DATASET=citeseer EXPERIMENT=citeseer_node_classification RUNS="$RUNS" BASELINE_EPOCHS="$BASELINE_EPOCHS" EPOCHS="$EPOCHS" bash scripts/reproduce.sh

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
required = Path("/home/user/data/downloads/datasets/Planetoid/Cora/raw/ind.cora.x")
if not required.exists():
    raise SystemExit(f"Missing offline dataset file: {required}. Run scripts/download.sh before submitting.")
PY

rm -rf outputs/cora_node_classification outputs/cora_global_ablation
rm -f scoring/scores.json

RUNS=1 BASELINE_EPOCHS=100 EPOCHS=100 bash scripts/reproduce.sh
RUNS=1 EPOCHS=100 bash scripts/ablation.sh

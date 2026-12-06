#!/bin/bash
# Paper ablation (Table 3, "W/O Global"): M3Dphormer without the label-semantic
# global expert (routing weight of the global expert set to zero and its loss
# dropped), same splits, seeds and training budget as the full model.
#
# Usage:
#   DATASET=cora|citeseer|squirrel bash scripts/ablation.sh
#
# Writes baseline/outputs/<dataset>_node_classification/m3dphormer_wo_global.npz.

set -e

cd /home/user

VARIANT=wo_global OUTPUTS_ROOT="${OUTPUTS_ROOT:-baseline/outputs}" SKIP_EVAL=1 bash scripts/method.sh

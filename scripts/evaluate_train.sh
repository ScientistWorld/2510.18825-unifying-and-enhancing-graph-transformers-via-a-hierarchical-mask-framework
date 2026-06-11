#!/bin/bash
# Evaluate the visible anti-shortcut train slice from saved prediction artifacts.
#
# Usage mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_train.sh [experiment]
#
# With no experiment argument, all experiments from scoring/reference.json are
# scored. The evaluator enumerates method artifacts from outputs/<experiment>/*.npz
# and writes scoring/scores_train.json.

set -e

cd /home/user

mkdir -p scoring

experiment="${1:-all}"
python eval/train/evaluate_predictions.py --experiment "$experiment" --scores scoring/scores_train.json

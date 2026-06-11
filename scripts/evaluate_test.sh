#!/bin/bash
# Evaluate the held-out anti-shortcut test slice from saved prediction artifacts.
#
# Usage mirrors scripts/evaluate.sh:
#   ./scripts/evaluate_test.sh [experiment]
#
# With no experiment argument, every experiment and method entry present in
# scoring/scores_train.json is scored on the held-out slice. If train scores do
# not exist, this falls back to enumerating artifacts from disk for standalone
# smoke use.

set -e

cd /home/user

mkdir -p scoring

experiment="${1:-all}"
python eval/test/evaluate_predictions.py --experiment "$experiment" --scores scoring/scores_test.json

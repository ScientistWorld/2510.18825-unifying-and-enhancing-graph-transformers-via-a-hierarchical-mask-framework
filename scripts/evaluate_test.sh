#!/bin/bash
# Hidden-test scoring of every prediction artifact on disk.
#
#   bash scripts/evaluate_test.sh          (no arguments)
#
# Scores outputs/<experiment>/*.npz for every experiment defined by the hidden
# evaluator (eval/test/), against answers that live only in eval/test/. Writes
# scoring/scores_test.json (any old copy is deleted first). Each entry is scored
# independently; a missing, malformed or invalid artifact gets worst values.

set -e

cd /home/user

mkdir -p scoring
python eval/test/evaluate_predictions.py --scores scoring/scores_test.json

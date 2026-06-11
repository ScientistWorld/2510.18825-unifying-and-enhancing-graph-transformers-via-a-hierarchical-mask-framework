#!/bin/bash
# Run a one-seed PubMed extension, then score the saved artifacts.

set -e

cd /home/user

DATASET=pubmed EXPERIMENT=pubmed_node_classification RUNS=1 BASELINE_EPOCHS=300 bash scripts/baseline.sh gcn
DATASET=pubmed EXPERIMENT=pubmed_node_classification RUNS=1 bash scripts/method.sh
bash scripts/evaluate.sh pubmed_node_classification

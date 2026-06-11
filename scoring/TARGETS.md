# Evaluation Targets

## Primary: cora_node_classification

Tests whether a graph node-classification system improves held-out Cora accuracy under the paper's released split protocol.

- **Metric:** `accuracy` (higher is better)
- **Stability metric:** `accuracy_std` (lower is better)
- **How to run:** run `scripts/evaluate.sh cora_node_classification` after a method has written prediction artifacts to `outputs/cora_node_classification/`.

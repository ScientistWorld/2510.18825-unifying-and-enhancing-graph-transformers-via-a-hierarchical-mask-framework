# Evaluation Targets

## Primary: cora_node_classification

Tests whether a graph node-classification system improves held-out Cora accuracy under the paper's released split protocol.

- **Metric:** `accuracy` (higher is better)
- **Stability metric:** `accuracy_std` (lower is better)
- **How to run:** run `scripts/evaluate.sh cora_node_classification` after a method has written prediction artifacts to `outputs/cora_node_classification/`.

## Ablation: cora_matched_ablation

Tests whether the full graph model retains an accuracy advantage when compared with a matched ablated variant on the same Cora split and training budget.

- **Metric:** `accuracy` (higher is better)
- **Stability metric:** `accuracy_std` (lower is better)
- **How to run:** run `scripts/evaluate.sh cora_matched_ablation` after full and ablated method artifacts have been written to `outputs/cora_matched_ablation/`.

## Extension: citeseer_node_classification

Tests whether the main node-classification comparison also holds on CiteSeer under the paper's released split protocol and hyperparameters.

- **Metric:** `accuracy` (higher is better)
- **Stability metric:** `accuracy_std` (lower is better)
- **How to run:** run `scripts/evaluate.sh citeseer_node_classification` after a method has written prediction artifacts to `outputs/citeseer_node_classification/`.

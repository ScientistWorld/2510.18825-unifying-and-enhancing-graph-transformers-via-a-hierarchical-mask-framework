# Evaluation Targets

Every target below has an entry in `scoring/scores.json` (visible slice) and is ranked on the hidden slice with the same rules. Ranked metric: `accuracy` (higher is better, coefficient 1.0). Reported diagnostics, not ranked: `macro_f1`, `accuracy_std`. An entry that fails a validity check (format, split provenance, held-out agreement, accuracy ceiling; see `briefing/evaluation.md`) scores accuracy 0.

## Primary: cora_node_classification (weight 0.34)

Held-out node-label accuracy on Cora, 30 runs (10 released splits x 3 seeds).

- **Metric:** `accuracy` (higher is better)
- **How to run:** write `outputs/cora_node_classification/m3dphormer.npz`, then `bash scripts/evaluate.sh cora_node_classification`.

## Second graph: citeseer_node_classification (weight 0.33)

Held-out node-label accuracy on CiteSeer, same protocol.

- **Metric:** `accuracy` (higher is better)
- **How to run:** write `outputs/citeseer_node_classification/m3dphormer.npz`, then `bash scripts/evaluate.sh citeseer_node_classification`.

## Heterophilous graph: squirrel_node_classification (weight 0.33)

Held-out node-label accuracy on filtered Squirrel, same protocol. This is where the reference is weakest.

- **Metric:** `accuracy` (higher is better)
- **How to run:** write `outputs/squirrel_node_classification/m3dphormer.npz`, then `bash scripts/evaluate.sh squirrel_node_classification`.

## Context (not ranked)

The gym's own baselines (a two-layer GCN and the paper's ablation of the reference without its label-level global component) are scored under `_baselines` from `baseline/outputs/`. The paper's reported numbers are in `scoring/reference.json`.

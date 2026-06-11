# Evaluation

## Metrics

The primary metric for the default reproduction is test accuracy on Cora node classification. Accuracy is the fraction of test nodes whose predicted class matches the ground-truth label; higher is better. For multi-run experiments, report mean accuracy and standard deviation across runs.

## Baselines and Targets

The paper reports the following Cora results under its random split protocol:

- GCN baseline: 86.53 +/- 1.61 accuracy points.
- Proposed method: 88.48 +/- 1.94 accuracy points.
- W/O Global ablation: 87.95 +/- 2.03 accuracy points.

The reproduction stores these as decimal fractions in `scoring/reference.json`: 0.8653 for GCN, 0.8848 for the proposed method, and 0.8795 for the no-global ablation.

## Evaluation Protocol

Use the Cora graph with the paper's released random split file. The training script writes prediction artifacts under `outputs/cora_node_classification/` for the main comparison and `outputs/cora_global_ablation/` for the ablation. The evaluator reads those artifacts, computes test accuracy from saved logits and labels, and writes `scoring/scores.json`.

The evaluator is method-agnostic: it does not import from `method/` and does not rerun training. Future methods should write the same artifact format so they can be scored by `scripts/evaluate.sh`.

# Evaluation

## Metrics

The primary metric for the default reproduction is test accuracy on Cora node classification. Accuracy is the fraction of test nodes whose predicted class matches the ground-truth label; higher is better. For multi-run experiments, report mean accuracy and standard deviation across runs.

## Baselines and Targets

The paper reports the following Cora results under its random split protocol:

- GCN baseline: 86.53 +/- 1.61 accuracy points.
- Proposed method: 88.48 +/- 1.94 accuracy points.
- W/O Global ablation: 87.95 +/- 2.03 accuracy points.
- CiteSeer GCN baseline: 75.97 +/- 1.93 accuracy points.
- CiteSeer proposed method: 77.53 +/- 1.56 accuracy points.

The reproduction stores these as decimal fractions in `scoring/reference.json`: 0.8653 for Cora GCN, 0.8848 for the Cora proposed method, 0.8795 for the Cora no-global ablation, 0.7597 for CiteSeer GCN, and 0.7753 for the CiteSeer proposed method.

## Evaluation Protocol

Use the Cora and CiteSeer graphs with the paper's released random split files. The training script writes prediction artifacts under `outputs/cora_node_classification/` and `outputs/citeseer_node_classification/` for main comparisons and `outputs/cora_global_ablation/` for the ablation. The evaluator reads those artifacts, computes test accuracy from saved logits and labels, and writes `scoring/scores.json`.

The evaluator is method-agnostic: it does not import from `method/` and does not rerun training. Future methods should write the same artifact format so they can be scored by `scripts/evaluate.sh`.

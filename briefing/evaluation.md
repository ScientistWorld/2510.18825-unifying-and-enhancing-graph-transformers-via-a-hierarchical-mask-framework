# Evaluation

## Metrics

The primary metric for the default reproduction is test accuracy on Cora node classification. Accuracy is the fraction of test nodes whose predicted class matches the ground-truth label; higher is better. For multi-run experiments, report mean accuracy and standard deviation across runs.

## Reference Targets

The paper reports the following accuracy targets under its random split protocol:

- Cora baseline: 86.53 +/- 1.61 accuracy points.
- Cora submitted system: 88.48 +/- 1.94 accuracy points.
- Cora matched ablated system: 87.95 +/- 2.03 accuracy points.
- CiteSeer baseline: 75.97 +/- 1.93 accuracy points.
- CiteSeer submitted system: 77.53 +/- 1.56 accuracy points.

The reproduction stores these as decimal fractions in `scoring/reference.json`: 0.8653 for the Cora baseline, 0.8848 for the Cora submitted system, 0.8795 for the Cora matched ablation, 0.7597 for the CiteSeer baseline, and 0.7753 for the CiteSeer submitted system.

## Evaluation Protocol

Use the Cora and CiteSeer graphs with the paper's released random split files. The training script writes prediction artifacts under `outputs/cora_node_classification/` and `outputs/citeseer_node_classification/` for main comparisons and `outputs/cora_matched_ablation/` for the ablation. The evaluator reads those artifacts, computes test accuracy from saved logits and labels, and writes `scoring/scores.json`.

The evaluator is method-agnostic: it does not import from `method/` and does not rerun training. Future methods should write the same artifact format so they can be scored by `scripts/evaluate.sh`.

# Scientist Constraints

## Data

Use the provided Cora and CiteSeer graphs and the released split files at `data/splits/cora-split.npy` and `data/splits/citeseer-split.npy`. Do not replace the split, add external labeled nodes, or train on the test labels. The benchmark is meant to compare methods under the same transductive node-classification setting.

## Evaluation

Write prediction artifacts in the existing `outputs/cora_node_classification/*.npz` format and score them with `scripts/evaluate.sh`. Do not modify `eval/` to special-case a method. The evaluator must remain method-agnostic and must read saved outputs rather than rerunning a method.

For the ablation target, write artifacts under `outputs/cora_matched_ablation/` with the same `.npz` format. The full and ablated systems must use the same Cora split and training budget so the comparison isolates the intended design difference.

## Resource Scope

Keep the benchmark within the provided Cora and CiteSeer citation-graph settings. Do not improve scores by switching to a larger dataset, adding external labeled data or pretraining corpora, or ensembling many independently trained models.

## Compliance Checklist

- [ ] Uses `data/splits/cora-split.npy` for train/validation/test nodes.
- [ ] Uses `data/splits/citeseer-split.npy` for CiteSeer train/validation/test nodes.
- [ ] Does not use test labels during training or model selection.
- [ ] Scores are produced by `scripts/evaluate.sh`.
- [ ] Ablation artifacts use the same split and training budget as the full method.
- [ ] `eval/` does not import from `method/`.
- [ ] No external labeled data or ensemble scaling is used for this experiment.

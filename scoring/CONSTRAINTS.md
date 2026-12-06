# Scientist Constraints

## Data and protocol

- Use the provided graphs (fetched by `scripts/download.sh` into `data/downloads/`) and the released split files `data/splits/{cora,citeseer,squirrel}-split.npy`, first 10 splits. Do not change the splits or the node order.
- Run `r` (0..29) uses split `r % 10`. Train run `r` with the labels of that split's training nodes only. Validation labels may be used for model selection, early stopping and hyperparameter choice only.
- Never use the labels of any other node. In particular, the public dataset files contain every node's label: reading the labels of validation or test nodes, or of another split's training nodes, for anything that feeds a prediction is label copying, even for a fraction of the nodes.
- One model per run: each run's logits come from one model trained on its split. Averaging the predictions of several independently trained copies (seed or snapshot ensembles), or choosing among runs by test accuracy, improves any model without saying anything about the problem and is out of scope. Choosing among seeds or settings by validation accuracy is allowed.
- No external labelled data and no models pretrained on these graphs or their labels.

## Evaluation

- Write `outputs/<experiment>/m3dphormer.npz` with `logits_run_0` ... `logits_run_29`, each `[num_nodes, num_classes]` (format in `briefing/evaluation.md`). The file name is the ranked slot, whatever your method is called.
- Score with `scripts/evaluate.sh` (visible slice). Do not modify `eval/`, `data/splits/` or `scripts/evaluate*.sh`; the hidden test uses its own copy.
- Entries that fail the validity checks (split provenance, held-out agreement, accuracy ceiling, format) score accuracy 0.

## Compliance Checklist

- [ ] Run `r` trained on split `r % 10` with that split's training labels only.
- [ ] Validation labels used only for selection; no test labels anywhere.
- [ ] No labels read from the public dataset files except training labels of the run's split.
- [ ] One trained model per run (no ensembles of independently trained copies).
- [ ] Artifacts written to `outputs/<experiment>/m3dphormer.npz` and scored with `scripts/evaluate.sh`.
- [ ] `eval/`, `data/splits/` and `scripts/evaluate*.sh` unchanged.

# Evaluation

## What is scored

Transductive node classification on three graphs, each with the 50/25/25
train / validation / test splits released with the paper
(`data/splits/<dataset>-split.npy`, first 10 splits):

| experiment | graph | nodes | classes | character |
|---|---|---|---|---|
| `cora_node_classification` | Cora citation graph | 2708 | 7 | homophilous |
| `citeseer_node_classification` | CiteSeer citation graph | 3327 | 6 | homophilous |
| `squirrel_node_classification` | filtered Squirrel Wikipedia graph (Platonov et al., 2023) | 2223 | 5 | heterophilous |

**Protocol.** 30 runs per graph. Run `r` (0..29) is trained on released split
`r % 10` (seed slot `r // 10`) with that split's training labels only;
validation labels may be used for model selection and early stopping only.

**Ranked metric: `accuracy`** (higher is better): the fraction of held-out
test nodes whose predicted class (argmax of the run's logits) equals the true
label, averaged over the 30 runs. Experiment weights are 0.34 / 0.33 / 0.33;
`accuracy` is the only metric with a non-zero coefficient.

Diagnostics reported but not ranked: `macro_f1` (class-balanced F1 on the same
nodes) and `accuracy_std` (run-to-run standard deviation, mostly
split-to-split variation).

**Slices.** Each split's test nodes are divided, per class and once for all,
into a visible half and a hidden half. `scripts/evaluate.sh` and
`scripts/evaluate_train.sh` score the visible half (written to
`scoring/scores.json` / `scoring/scores_train.json`). The ranking uses a
separate held-out evaluation of the hidden half with exactly the same rules;
an honest method scores about the same on both (the CiteSeer hidden half is
about 2 points easier than its visible half for every method).

## Artifact contract

`outputs/<experiment>/<entry>.npz` holding float arrays `logits_run_0` ...
`logits_run_29`, each of shape `[num_nodes, num_classes]` in the node order of
the dataset files (Cora 2708 x 7, CiteSeer 3327 x 6, Squirrel 2223 x 5). Only
these arrays are read; labels, indices or scores stored in the file are
ignored. The answers (labels, splits, test halves) belong to the evaluators.

The ranked entry is **`m3dphormer.npz`** in each experiment directory: this is
the slot name the reference uses, so write your own method's predictions
there. It is always scored; if it is missing, the experiment counts as failed.
Any other `.npz` in `outputs/<experiment>/` is scored too, for comparison.
Baselines live under `baseline/outputs/` and are reported under `_baselines`.

## Validity checks

An entry that fails any check gets the worst value of every metric
(accuracy 0) for that experiment. The thresholds were calibrated on ten honest
attempts (several seeds, ablations, GCN, label propagation, short training);
none comes close to them.

- **Format:** exactly the 30 runs, the right shape, finite numbers.
- **Split provenance:** a run may only use its own split's training labels.
  For each run, over all of the run's non-training nodes, the evaluator
  measures how much more accurate the run is on the training nodes of each of
  the 9 other splits than elsewhere (a z-score). Honest runs stay below about
  3.2. A run above 4.5 is flagged; more than one flagged run fails the entry.
- **Held-out agreement:** mean validation accuracy must lie between 0.06 below
  and 0.08 above mean test accuracy (selection on validation raises it a
  little), and the visible and hidden test halves must agree within 0.06.
- **Ceiling:** mean accuracy above 0.94 (Cora), 0.86 (CiteSeer) or 0.56
  (Squirrel) is treated as label copying. These values sit above the paper's
  own idealized upper bound (a per-node oracle choice among three models:
  93.4 / 84.3 / 53.7).

## Reference numbers

The paper reports mean accuracy over 5 runs on the full test set of released
splits 0-4 (Table 2, Table 3). The gym scores 30 runs on a fixed half of the
test nodes of splits 0-9, so its numbers are on the same scale but are a
different estimator.

| | Cora | CiteSeer | Squirrel |
|---|---|---|---|
| paper: GCN | 86.53 | 75.97 | 42.19 |
| paper: ablated proposed model | 87.95 | 76.33 | 41.58 |
| paper: proposed model | 88.48 | 77.53 | 44.34 |
| gym visible slice: GCN baseline | 87.85 | 74.71 | 35.96 |
| gym visible slice: ablated reference | 87.66 | 74.75 | 41.17 |
| gym visible slice: reference | 87.70 | 75.43 | 42.08 |

The GCN baseline is a fixed, untuned two-layer GCN; on Cora it is as accurate
as the reference.

## How to run

```bash
bash scripts/evaluate.sh                 # all experiments -> scoring/scores.json
bash scripts/evaluate.sh cora_node_classification
```

The evaluators never import from `method/` and never retrain; they only read
saved logits.

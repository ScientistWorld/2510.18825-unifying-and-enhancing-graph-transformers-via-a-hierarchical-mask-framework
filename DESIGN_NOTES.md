# Train/Test Evaluation Design Notes

## Checks performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate_predictions.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate_predictions.py` and writes `scoring/scores_test.json`.
- Read both slice evaluators. They score saved `.npz` prediction artifacts from `outputs/<experiment>/` and do not import from `method/` or rerun the paper algorithm.
- Checked for train/test cross-imports and test-path leakage with grep. The only `eval/train` or `eval/test` references are the two wrapper scripts.
- Checked `scoring/reference.json` for paper-agreement metric names and required metric fields.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stub exists.
- Ran `bash -n` on both evaluation scripts and validated `scoring/reference.json` as JSON.

## Changes made

- Added `macro_f1` to both train and test evaluators. This makes majority-class or class-skew shortcuts less attractive than optimizing aggregate accuracy alone.
- Added `log_loss` to both train and test evaluators. This penalizes brittle, confidently wrong logits and gives the held-out slice another way to expose over-tuned decision boundaries.
- Added required `description` fields for every metric in `scoring/reference.json`.
- Added `macro_f1` and `log_loss` metric entries to every existing experiment in `scoring/reference.json`, without creating new experiments or modifying paper-reported result values.

## Runtime concerns for the next iteration

- The new `log_loss` metric assumes saved logits are indexed by integer class labels, matching the existing accuracy calculation. The runner should watch for artifacts with non-contiguous label IDs or logits whose class order does not match labels.
- The train/test split is a deterministic stratified half of each paper-held-out test set. This is appropriate for lightweight anti-shortcut scoring, but small per-class slices can make `macro_f1` noisier than accuracy.
- The top-level legacy evaluator `eval/evaluate_predictions.py` still scores the full held-out set and does not include the new metrics. I did not edit it because this iteration was scoped to `eval/train/`, `eval/test/`, the train/test scripts, and `scoring/reference.json`.

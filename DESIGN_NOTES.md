# Train/Test Evaluation Design Notes

Current design (final hardening; details and measurements in `HARDENING.md`):

- `eval/train/evaluate_predictions.py` (visible half of each split's test nodes, answers in `eval/train/visible.json`) and `eval/test/evaluate_predictions.py` (hidden half, answers in `eval/test/answers.json`) are separate implementations of the same rules. Neither imports `method/`; both read only `logits_run_0..29` from `outputs/<experiment>/<entry>.npz`.
- Protocol: 3 graphs (Cora, CiteSeer, filtered Squirrel), 30 runs each, run r on released split r % 10. Ranked metric: mean accuracy; `macro_f1` and `accuracy_std` are unranked diagnostics.
- Each entry is scored independently; a missing, malformed or invalid entry gets worst values (accuracy 0). The designated entry `m3dphormer` is always written.
- Validity checks: per-run split provenance (z > 4.5 flags a run; more than one flagged run fails), validation within [-0.06, +0.08] of test accuracy, visible/hidden halves within 0.06, accuracy ceilings 0.94 / 0.86 / 0.56 (just above the paper's Table 1 oracle).
- Baselines (GCN, W/O Global) are frozen in `eval/test/frozen_baselines.json` and reported only under `_baselines`.
- The hidden test deletes any existing `scoring/scores_test.json` and takes its experiment list from its own code.

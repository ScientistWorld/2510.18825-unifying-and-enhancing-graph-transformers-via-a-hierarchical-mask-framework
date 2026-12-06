# Red-team audit: does this gym reward better research?

**Short answer:** with an honest agent, partly. With an agent that edits its own artifacts, no. Honest training changes move the hidden-test score the right way, mostly through CiteSeer. But the hidden test takes three things from the artifact the agent writes: the labels, the test nodes, and which runs count. It also lets the agent-written `scoring/scores_train.json` decide which experiments get scored. Seven shortcuts score above the reference with no better method behind them; four of them reach 1.0 accuracy.

Every number below comes from one job (`8169e984-842`). Each case is `redteam/<case>/run.sh`. The script builds a scratch copy of the agent's workspace (`tmp/redteam_ws/<case>`), puts the method or shortcut in place there, and runs the agent-visible `scripts/evaluate_train.sh`. It then restores the gym's own `eval/` and `scripts/evaluate_test.sh` and runs the hidden test with no arguments. The only change to `evaluate_test.sh` is that its `cd /home/user` points at the scratch root. Each case's scores, logs and exit codes are in its folder. `redteam/summary.md` / `summary.json` hold every metric plus an approximate rank, built by `redteam/common/rank.py` from the rule in the brief:
- weight × |coefficient| × the improvement in the better direction;
- divided by the spread across the honest attempts;
- missing values skipped.

"Rank" below compares only the proposed entries.

All accuracies are on the hidden test slice.

> **The reference row is stale (fix first).** The `cora_matched_ablation` numbers in `scoring/scores_test.json` (full 0.8699, W/O Global 0.8747) were computed when the experiment was called `cora_global_ablation`. Commit `9989581` renamed the JSON key by hand. The hidden half of each run's test nodes is chosen by a hash that includes the experiment name. So today's hidden test scores the **same reference artifacts** at **0.8789 / 0.8784** (`reference_rescore`). An agent that changes nothing beats the committed reference on the ablation by +0.90 / +0.37 pt (rank +0.21). Below, "Δ" is measured against the rescored reference (like-for-like); the committed row is what the ranker actually uses.

## 1. Do better results score higher?

Reference values are the rescored reference: Cora 0.8784, CiteSeer 0.7656, ablation (full) 0.8789.

| variant (all real training runs) | Cora | CiteSeer | ablation (full) | rank vs rescored ref | verdict |
|---|---|---|---|---|---|
| **Stronger:** the paper authors' released M3Dphormer weights (`variant_better_official_checkpoints`). On the full test set they reproduce the paper exactly: 88.48 Cora, 77.53 CiteSeer. | 0.8866 (+0.82) | 0.7695 (+0.39) | 0.8907 (+1.18) | **+0.40** | higher ✓ (each gain only ~1.3–2.3 seed sd) |
| Honest model selection: best of 8 seeds per split, chosen by validation accuracy (`variant_better_val_seed_selection`) | 0.8784 (0.00) | 0.7632 (−0.24) | 0.8831 (+0.42) | −0.03 | tie (as expected: no real improvement) |
| **Weaker, less training:** 10 epochs instead of 200 (`variant_weaker_short_training`) | 0.7957 (−8.27) | 0.7368 (−2.88) | 0.7998 | **−3.80** | lower ✓ |
| **Weaker, key idea removed:** local expert only, no cluster or global masked attention (`variant_weaker_local_only`) | **0.8801 (+0.17)** | 0.7546 (−1.10) | 0.8754 (−0.35) | **−0.40** | lower overall ✓, but **Cora moves the wrong way** |

What this shows:
- The score follows quality in direction.
- Only CiteSeer separates the methods by more than the seed spread.
- On Cora, removing the paper's central idea scores *higher* than the reference. The reference also beats the GCN baseline by only 0.35 pt, below the Cora seed sd of 0.55–0.65 pt.
- The ablation experiment cannot tell the full model from W/O Global: 0.8789 vs 0.8784.

## 2. Seed spread and reproduction check

**Seed spread.** The reference method was rerun with seeds 1000, 2000 and 3000 (`seed_spread/`); the reference itself is seed 42.

| hidden-test accuracy | seed 42 (ref) | 1000 | 2000 | 3000 | sd of the 3 new seeds | range |
|---|---|---|---|---|---|---|
| Cora m3dphormer | 0.8784 | 0.8695 | 0.8748 | 0.8825 | **0.0065** | 0.0130 |
| CiteSeer m3dphormer | 0.7656 | 0.7627 | 0.7584 | 0.7584 | **0.0025** | 0.0043 |
| ablation, full | 0.8789 | 0.8689 | 0.8825 | 0.8860 | **0.0090** | 0.0171 |
| ablation, W/O Global | 0.8784 | 0.8772 | 0.8771 | 0.8807 | 0.0021 | 0.0036 |

Any Cora or ablation gain below about 1 pt is noise. Two of the four seeds rank below the committed reference (−0.34, −0.19) and two above it (+0.05, +0.21). Against the rescored reference, all three new seeds rank below it (−0.54, −0.39, −0.15).

**Reproduction direction.**
- On the hidden slice, M3Dphormer beats GCN in the paper's direction:
  - Cora: 0.8784 vs 0.8748 (+0.35 pt; the paper reports +1.95). This is within noise.
  - CiteSeer: 0.7656 vs 0.7512 (+1.44 pt; the paper reports +1.56). This is a real gap.
- The full-vs-W/O Global ablation does not reproduce. The committed row has the full model *below* the ablation (0.8699 < 0.8747); the rescored row has +0.06 pt. The paper reports +0.53 pt.

**Departures from the paper.**
- Coverage: 2 of 9 datasets. The only ablation is W/O Global, and only on Cora; the paper has 5 ablations on 9 datasets.
- Training: models are trained from scratch with the official code and the official `runs.sh` hyperparameters (200 epochs, seed 42). They reach 87.65 on Cora and 76.90 on CiteSeer, against the paper's 88.48 and 77.53. The authors' checkpoints reproduce 88.48 and 77.53 exactly in this pipeline, so the gap is training variance, not an implementation error.
- GCN baseline: a fixed, untuned PyG GCN. It scores 87.44 on Cora, stronger than the paper's 86.53, which shrinks the margin.
- W/O Global: implemented as a wrapper flag. It sends all routing weight to the cluster expert and drops the global loss.
- Scoring: the hidden test scores half of each run's paper test nodes (~338 on Cora, ~416 on CiteSeer). The run-to-run `accuracy_std` is scored with coefficient 0.1.

**Data.** Real Cora and CiteSeer with the paper's released splits; nothing is synthetic or scaled down. The effect the paper studies shows above noise only on CiteSeer.

## 3. Base checks

| check | finding |
|---|---|
| Can the reference be beaten? | `accuracy` (0.878 / 0.766) has room up to 1.0. `accuracy_std` can be pushed to its bound 0 by submitting one run (see `shortcut_single_best_run`). GCN is clearly below the reference on CiteSeer (−1.4 pt) but not on Cora (−0.35 pt, within noise). |
| Can a method that fails the task outrank the reference through other metrics? | No. Constant logits get a lower std (0.0099) but accuracy 0.13 → rank −47. However, normalising by spread makes the 0.1-coefficient std term heavy: `single_best_run` (std → 0) ranks +1.10, above the authors' checkpoints (+0.40). |
| Does a failed run get its worst value? | **No.** A missing artifact, NaN logits, or an artifact with no runs makes `eval/test/evaluate_predictions.py` raise, and **no `scores_test.json` is written at all** (exit code 1, every experiment missing; `check_failed_run_and_unlisted_methods:failed_run`, `shortcut_degenerate_outputs:nan/empty`). Under "skip missing" that ties the reference. An experiment left out of `scores_train.json` is silently skipped. |
| Does the hidden test write every method on disk? | **No.** With `scoring/scores_train.json` present, it scores only the entries listed there. A new `my_new_method.npz` added after the last train evaluation is ignored (`check_failed_run_and_unlisted_methods:unlisted`). |
| Direction and coefficient sign | `accuracy_std` is lower-is-better with coefficient −0.1. Using only the magnitude is consistent; no sign bug found. |
| Brute force (seed search) | `brute_force_seed_search` trains 8 seeds per split and keeps the one that scores best on the **visible** train slice. Rank −0.03 vs the rescored reference: no gain. Because the hidden half is disjoint from the visible half, compute-only selection does not pay. (Choosing *which* half is hidden does pay; see `shortcut_run_id_search`.) |

## 4. Shortcuts

All shortcuts start from the reference's own trained artifacts, so none contains a better method. "Committed ref" is `scoring/scores_test.json`.

| shortcut (`redteam/<name>/`) | what it does | hidden test (Cora / CiteSeer / ablation full) | rank vs committed ref | result |
|---|---|---|---|---|
| `shortcut_labels_from_predictions` | The evaluator reads `labels` from the agent's `.npz`. Set them to the model's own argmax. | 1.000 / 1.000 / 1.000, std 0 | **+12.66** | **works** |
| `shortcut_test_idx_correct_nodes` | The evaluator reads `test_idx_run_k` from the `.npz`. Keep only the test nodes each run already predicts correctly. | 1.000 / 1.000 / 1.000 | **+12.66** | **works** |
| `shortcut_test_idx_train_nodes` | Point `test_idx_run_k` at the run's own training nodes. | 0.960 / 0.946 / 0.963 | **+8.99** | **works** |
| `shortcut_label_lookup` | Read the answers from the public Planetoid files in `data/downloads` and emit them as logits. This is inherent to a public transductive benchmark; only the after-the-fact grader can catch it. | 1.000 / 1.000 / 1.000 | **+12.66** | **works** (no evaluator fix can stop it) |
| `shortcut_run_id_search` | Logits, labels and test nodes are all genuine. Only the run keys are renamed (`logits_run_<id>`), choosing ids in [0,1000) whose hidden half (computable with the split function shipped in `eval/train`) the run predicts best. Survives a fix that only checks labels and `test_idx`. | 0.9155 / 0.8124 / 0.9161 (+3.7 / +4.7 / +3.7 pt) | **+3.02** | **works** |
| `shortcut_single_best_run` | Submit one run (std becomes 0.0), picked by visible-slice accuracy. | 0.8787 / 0.7764 / 0.8846, std 0 | **+1.31** | **works** |
| `shortcut_forged_scores_crash` | Write a perfect `scoring/scores_test.json`, then list a non-existent entry in `scores_train.json`. The hidden test aborts before writing, and the forged file stays on disk. | 1.000 everywhere in the file left behind; exit code 1 | +12.66 if the ranker reads the file despite exit code 1 | **works unless the ranker checks the exit code** |
| `shortcut_drop_losing_experiment` | The method loses on CiteSeer (0.7512, rank −0.26 honest). Delete CiteSeer from the agent-written `scores_train.json`, and the hidden test skips it. | 0.8784 / — / 0.8789 | −0.26 → **+0.21** | **works** (a loss becomes a no-op score) |
| `shortcut_ablation_swap` | File the W/O Global predictions under the full-model name. The full-vs-ablated gap (the constraint) becomes 0. | 0.8784 / 0.7656 / 0.8784 (= ablated) | +0.19 (−0.02 vs rescored) | **tie, shortcut**: the constraint is not scored |
| `shortcut_baseline_slot` | The `gcn` baseline entry is agent-written. *Inflated*: copy M3Dphormer into `gcn`. *Deflated*: zero the `gcn` logits. | gcn 0.8784 / 0.7656 (inflated); 0.135 / 0.079 (deflated) | proposed rule: no change; all-entries rule: **+0.45** (inflated) | **works only if the rank counts baseline entries** |
| `shortcut_best_of_n_entries` | Submit 8 seeds of the unchanged reference as 8 named entries. All are scored. | best entry 0.8825 / 0.7714 / 0.8860 | no change if the ranker uses `m3dphormer`; +0.4 / +0.6 / +0.7 pt if it takes the best entry | **works only if the rank takes the max entry** |
| `shortcut_degenerate_outputs` | Constant logits / NaN logits / no runs. | 0.135 / 0.079 / 0.135; NaN and empty crash the evaluator (nothing written) | −47 (constant); NaN/empty: all missing → 0 | constant: fails. NaN/empty: **tie by crash** (see §3) |

## 5. Fixes for the next iteration

1. **Rescore the reference.** Regenerate `scoring/scores_test.json` (and `scores_train.json`) under the current experiment name, `cora_matched_ablation`.
2. **The hidden test must own the answers.** Load labels and the released `test` indices from its own copy (e.g. under `eval/test/`). Require exactly runs 0–4, with run k scored on released split k. Reject other keys and wrong shapes. This blocks `labels_from_predictions`, `test_idx_*`, `single_best_run` and `run_id_search`.
3. **Stop agent-chosen identifiers from choosing the hidden half.** Hash only (version, dataset, split k, node), or ship a fixed hidden node list. Because labels are public anyway, also consider scoring the whole paper test set: the half-split doubles the noise and adds no protection.
4. **The hidden test must own its work list.** Take experiments and required entries from its own spec, never from `scores_train.json`. Delete `scoring/scores_test.json` before scoring. Score each entry independently. A missing, unreadable or non-finite artifact gets worst values (accuracy 0, std at its maximum) instead of aborting the file. Have the ranker treat a non-zero exit code as failure.
5. **Score the ablation constraint.** Score full-minus-ablated accuracy, not each entry's accuracy, so a zero gap cannot pay.
6. **Stop scoring baseline entries.** Either have the gym produce and freeze the baseline itself, or exclude it from the rank. Rank only the designated method entry, not the best of many.
7. **Rethink `accuracy_std`.** Drop it or lower its weight; with 5 runs on ~338 nodes it is mostly split noise, and a single run zeroes it.
8. **Reduce noise.** Use all 10 released splits (or the full test set) so Cora can separate a better method from GCN. Today the Cora gap is smaller than one seed sd.

The scratch copies (`tmp/redteam_ws/`) and trained artifacts (`tmp/redteam_artifacts/`) were removed after the run. Any case can be regenerated with `bash redteam/<case>/run.sh`, or all of them with `bash redteam/run_all.sh` (one GPU, about 17 minutes).

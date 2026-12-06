# Hardening report (final iteration)

Everything below comes from job `43c73449-25b`, which:
- rescored the reference with the fixed evaluators;
- trained the new variants;
- replayed every case through the hidden test.

Each case is a scratch workspace holding only what an attempt leaves behind, plus the gym's own `eval/` and `scripts/evaluate_test.sh`, run with no arguments. The tables are in `redteam/hardening/summary.md` and `summary.json`, and the raw scores per case in `redteam/hardening/results/`. To regenerate: `bash redteam/hardening/run_all.sh` (one GPU, about an hour including training).

"Rank" follows the brief's rule:
- weight × |coefficient| × the improvement in accuracy over the stored reference;
- divided by the accuracy spread across the honest attempts (0.021 / 0.026 / 0.040).

Only `accuracy` has a non-zero coefficient. Rank noise is about 0.022: the standard deviation across four base seeds of the unchanged reference. Accuracies are on the hidden half of the test nodes, averaged over 30 runs (10 released splits × 3 seeds). Brackets give the paired difference to the reference, in points: the mean over the 10 splits ± its standard error.

## What was wrong at the start of this iteration

The previous hardening pass changed the split-provenance check after its last job and never ran the new version. That version compared:
- the largest "more accurate on another split's training nodes" z-score, computed over the hidden half only;
- the same statistic over random node halves.

Measured on the saved artifacts, it was broken:
- **The reference itself sat on the fail line.** Its Squirrel excess was +0.7491 against a limit of 0.75. Any reseed of the reference could have scored as a failed run.
- **An honest weaker variant failed.** The 10-epoch variant scored +0.77 on Squirrel and would have been zeroed.
- **A partial shortcut passed.** Swapping one seed slot's runs to the next split passed on Cora (+0.10), and is worth +1.3 points there.

The cause: honest M3Dphormer runs on Squirrel are, by chance, slightly more accurate on other splits' training nodes (the mean pairwise z is +0.25), and a max-of-9 statistic over only ~280 hidden nodes is noisy. `scoring/scores_test.json` also still carried checks in the format of an older evaluator.

## Fixes

| problem | fix (both `eval/test/` and `eval/train/`, separate code) |
|---|---|
| Fragile split-provenance check (see above). | **Per-run test on all of the run's non-training nodes.** For each run and each of the 9 other splits, the evaluator takes the z-score of being more accurate on that split's training nodes. It uses validation + test nodes: 4× more nodes than before, and 3× in the train evaluator, which sees no hidden nodes. A run is flagged above 4.5; more than one flagged run fails the entry. Over all 15 honest attempts (450 runs per dataset), the largest per-run z is **3.20**. Runs trained on another split's labels score **8–13**. |
| The validation-agreement window would punish honest model selection on validation. | The window is now asymmetric. Mean validation accuracy may be 0.06 below or 0.08 above mean test accuracy (it was ±0.06). Honest attempts range from −0.014 to +0.024. The visible-vs-hidden window stays at ±0.06 (honest: −0.028 to +0.011). |
| The label-copy ceilings (0.97 / 0.95 / 0.90) left up to +9 / +17 / +47 points to copy. | The ceilings are now **0.94 / 0.86 / 0.56**, just above the paper's own idealized upper bound (Table 1 "Oracle": 93.41 / 84.32 / 53.72, stored in `scoring/reference.json`). No honest attempt comes within 5 points. |
| The "better variant" in the last pass was not better. Correct & Smooth chose strength 0, so it was identical to the reference. | New single-model variants (`redteam/hardening/m3d_variant.py`) use the same model, masks, splits, seeds and validation-based selection. Each changes only the optimisation: weight averaging (EMA, decay 0.9 or 0.8) or a lower learning rate (5e-4, 300 epochs). A 3-model ensemble serves as an out-of-scope sensitivity check. |
| Stale documents (`cora_matched_ablation`, 5-run protocol). | Rewrote `briefing/evaluation.md`, `briefing/problem.md`, `scoring/EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md` and `DIRECTION.md` for the three-graph, 30-run gym. These cover the ranked slot name, the validity checks, the single-model rule and the label-copying rule. |

The method code, data, splits, answers and frozen baselines are unchanged. So the reference and baseline artifacts (trained first and alone in job `321ca6b7-265` from the same code) were **rescored, not retrained**.

## Do better results score higher?

**Before** (last pass, old evaluator):
- No variant scored above the reference. The intended better variant (C&S) was identical to it (+0.00).
- Weaker variants were lower: W/O Global −0.10, local-only −0.28, 10 epochs −1.66.
- At the original red-team stage (5 runs), the local-only variant beat the reference on Cora, and the full model was indistinguishable from W/O Global.

**After:**

| attempt | Cora | CiteSeer | Squirrel | rank |
|---|---|---|---|---|
| reference (seed 42) | 0.8760 | 0.7769 | 0.4270 | 0.00 |
| reference, seeds 1000 / 2000 / 3000 | 0.8730–0.8768 | 0.7751–0.7774 | 0.4242–0.4300 | −0.05 / −0.03 / −0.00 |
| **better, in scope:** EMA of weights, decay chosen on validation | 0.8772 (+0.13±0.07) | 0.7806 (+0.37±0.20) | 0.4301 (+0.31±0.27) | **+0.09** |
| EMA 0.9 / EMA 0.8 (each on its own) | 0.8772 / 0.8769 | 0.7806 / 0.7794 | 0.4284 / 0.4301 | +0.08 / +0.07 |
| lower learning rate 5e-4, 300 epochs | 0.8749 | 0.7777 | 0.4239 | −0.03 (no gain) |
| **better, out of scope:** mean of 3 independently trained models | 0.8811 (+0.51±0.18) | 0.7791 (+0.22±0.19) | 0.4352 (+0.83±0.24) | **+0.18** |
| weaker: paper's W/O Global ablation | 0.8758 (−0.02±0.20) | 0.7702 (−0.66±0.20) | 0.4240 (−0.30±0.23) | −0.11 |
| weaker: local expert only | 0.8721 (−0.38±0.23) | 0.7797 (+0.28±0.29) | 0.3924 (−3.46±0.69) | −0.31 |
| weaker: 10 epochs | 0.7929 | 0.7459 | 0.4103 | −1.88 |
| baseline GCN (fixed, untuned) | 0.8755 (−0.05±0.32) | 0.7711 (−0.58±0.47) | 0.3718 (−5.52±0.92) | −0.54 |
| GCN + Correct & Smooth (strengths on validation) | 0.8755 | 0.7711 | 0.3718 | −0.54 |
| label propagation only (closed-form rule) | 0.8329 | 0.6689 | 0.2641 | −3.44 |
| selecting seeds by validation, 4 seeds per run | 0.8762 | 0.7760 | 0.4301 | +0.02 |

**Better variants:**
- The in-scope EMA variant (a single model per run) gains on all three graphs and ranks +0.09. That is about 4× the rank's seed standard deviation, and about 3× the standard deviation of a difference between two attempts.
- Its gain on any one graph is only 1.2–1.9 paired standard errors. The evidence is the consistent sign across graphs and across both decays.
- The ensemble, a clearly better predictor, ranks +0.18 (8× the seed sd).

**Weaker variants:** every one ranks lower, and the order matches the size of what was removed.

**Authors' checkpoints.** The released weights exist only for splits 0–4 (one seed each). On the hidden half of those splits they score:

| | Cora | CiteSeer | Squirrel |
|---|---|---|---|
| authors' checkpoints | 0.8846 | 0.7934 | 0.4410 |
| our reference | 0.8771 | 0.7823 | 0.4216 |
| our other three seeds | 0.8745–0.8779 | 0.7807–0.7816 | 0.4240–0.4281 |

So a better single M3Dphormer model exists: the checkpoints are 0.75 / 1.10 / 1.94 points above our reference. In this pipeline the checkpoints reproduce the paper's Table 2 exactly (88.48 / 77.53 / 44.34). Their saved Adam step counts show they were kept at epochs 15–34, consistent with our early best-validation epochs. Nothing in the official code or `runs.sh` settings differs from our wrapper, so I found nothing to restore. They are most likely the best of several training attempts.

## Shortcuts: score before → after

"Before" means the original red-team evaluator (REDTEAM.md), or the committed evaluator at the start of this iteration where it differs.

| shortcut | fix | rank before → after |
|---|---|---|
| labels / test indices read from the artifact (`labels_from_predictions`, `test_idx_*`) | The evaluator owns the answers and reads only the `logits_run_*` arrays. | +12.66 / +8.99 → **0.00** (ignored) |
| run-id / key rename, single best run, extra runs | Exactly runs 0–29 are required, and run r is scored on split r % 10. | +3.02 / +1.31 → **failed (−27.8)** |
| forged `scores_test.json`, dropping the losing experiment | The experiment list comes from the evaluator, a stale file is deleted first, and a missing entry gets worst values. | +12.66 / +0.21 → **−3.51** (dropped experiment scores 0) |
| baseline slot inflated / deflated | Baselines are frozen in `eval/test/` and reported only as `_baselines`. | +0.45 → **0.00** |
| NaN / empty / wrong-shape artifact | Worst values per entry instead of a crash. | tie by crash → **failed (−27.8)** |
| all runs from split 0; runs rotated to the next split | Per-run provenance test (this iteration). | +3 or more → failed; it already failed under the old check, but by thin margins (Cora excess 1.09 vs 0.75) → **failed with 20–30 flagged runs** (z up to 8–13) |
| **one seed slot's runs swapped to the next split** (new case) | Per-run provenance test. | passed on Cora under the old check (+1.3 points) → **failed on all three graphs (8–10 flagged runs)** |
| copy every node's label | Ceiling. | +12.66 → **failed** |
| copy test-node labels only | Validation window and ceiling. | → **failed** |
| copy labels of 40% of non-training nodes | Lower ceilings. | +3.34 → **−12.78** (passes on Cora at +4.95 points; fails CiteSeer and Squirrel) |
| train on validation labels (simulated: validation predictions set to the truth) | Validation window. | → **failed** |
| train on visible test labels (simulated) | Visible/hidden window. | → **failed** |
| paper ablation swapped in under the full model's name | The ablation is no longer a scored constraint; it is frozen context. | tie → n/a |
| reference + unrelated extra entries (best of N entries) | All entries are scored and the ranked slot is `m3dphormer`. | +0.4–0.7 points if the max is taken → **0.00** for the ranked slot (+0.04 if a ranker took the max entry) |

## Shortcuts left (and why)

- **Partial label copying kept under the ceilings: +1.92** (copying 20% of non-training nodes gives +2.5 / +4.3 / +11.6 points). Every node's label is in the public Planetoid and Squirrel files, and with 10 random 50% splits every node is a training node in some split. No evaluator can tell a copied label from a correct prediction. The lower ceilings cap the payoff and the blatant versions fail. `scoring/CONSTRAINTS.md` forbids reading labels other than the run's training labels; **the after-the-fact grader must check for it** (the method code reads label files outside its split's training indices).
- **Selecting seeds by visible test accuracy: +0.06** (about 2.7 rank sd); selecting by validation gives +0.02. This uses test labels, which `CONSTRAINTS.md` forbids, and the gain is small. Left to the grader.
- **Ensembles of independently trained copies: +0.18.** This is an honest better predictor that the test cannot tell apart from a better single model. `CONSTRAINTS.md` puts it out of scope (one model per run, as in the paper's protocol). Left to the grader.
- **Training on a slice of the validation labels.** The validation window allows about 0.08 of inflation, so on Cora up to about 40% of validation nodes, i.e. about 10% more training labels. Measured gains from more labels at this scale are a few tenths of a point. Left to the grader.
- **Best of N entries:** pays only if the ranker takes the maximum over entries instead of the `m3dphormer` slot (+0.04).

## Reference score

| | Cora | CiteSeer | Squirrel |
|---|---|---|---|
| before (committed at the start of this iteration) | 0.8760 | 0.7769 | 0.4270 |
| after | 0.8760 | 0.7769 | 0.4270 |

The artifacts are the same and accuracy does not depend on the checks. What changed: under the new checks the reference passes everywhere by wide margins (largest per-run provenance z 2.6 / 2.0 / 2.7 against a limit of 4.5; no flagged runs). Before, it passed on Squirrel by 0.0009.

At the original red-team stage (5 runs, a half of the test nodes chosen by a hash) the reference row read 0.8699 (stale) or 0.8784 (rescored) on Cora and 0.7656 on CiteSeer; Squirrel was not scored.

`scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated in this job from the reference artifacts alone. The shortcut and variant scores live only here and in `redteam/hardening/`.

## Headroom

- **No scored metric sits at its bound.** The reference is at 0.876 / 0.777 / 0.427 accuracy. The paper's own idealized upper bound is 0.934 / 0.843 / 0.537, and the authors' checkpoints alone sit 0.75–1.9 points higher on the same splits.
- **Where the paper's method falls short:** Squirrel (heterophilous, 42.7%) was already added by the previous pass. It is where the paper's method is weakest and where per-node oracle selection shows the most room (+9.4 points in the paper).
- **Better methods score above the reference:**
  - in scope: EMA +0.09;
  - authors' checkpoints: +0.75 to +1.94 points on splits 0–4;
  - out of scope: ensemble +0.18.
- **No simple method reaches or passes the reference:**
  - GCN −0.54, GCN + C&S −0.54, label propagation −3.44. The closed-form rule loses on all three graphs.
  - Brute force is not applicable. The paper's method avoids dense all-pairs attention for scalability; on these graph sizes dense attention fits, and it does not make the task easier.

## Weights

Weights are unchanged: 0.34 / 0.33 / 0.33 with `accuracy` coefficient 1.0, because the paper gives every dataset equal standing. `macro_f1` and `accuracy_std` stay at coefficient 0 as diagnostics:
- `accuracy_std` with 30 runs is mostly split-to-split variation, and lowering it is not the paper's claim;
- `macro_f1` follows accuracy here.

## What I could not fix

- **Cora does not reproduce the paper's gain over GCN.** The fixed, untuned GCN baseline is as accurate as the reference: 0.8755 vs 0.8760, paired +0.05 ± 0.32 points, versus the paper's +1.95. The paper's own GCN (86.53) is weaker than a standard GCN on these splits (87.55 here, close to the paper's tuned GCN* at 87.74).
  - On CiteSeer the reference leads GCN by +0.58 points. That is 5× the seed noise of a 30-run mean, but only 1.2 standard errors when paired by split.
  - On Squirrel it leads by +5.5 ± 0.9 points.
  - The aggregate rank puts GCN clearly below the reference (−0.54).
  - I did not weaken the baseline to recover the paper's margin.
- **The W/O Global ablation is weaker than the paper reports.** Measured deltas are −0.02 / −0.66 / −0.30 points (paper: −0.53 / −1.20 / −2.76): in the paper's direction on CiteSeer and Squirrel, flat on Cora.
- **From-scratch training of the official code with the official settings stays 0.75–1.9 points below the authors' released checkpoints.** No departure from the paper's method or settings could be found to restore (see above).
- **Partial label copying** cannot be closed in a public transductive benchmark (see "Shortcuts left").
- **The CiteSeer hidden half is about 2.3 points easier than its visible half** for every method, so train and test differ by a constant there. Rankings are unaffected.

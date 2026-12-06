#!/usr/bin/env python3
"""Hidden-test scorer: score every prediction artifact on disk.

Everything on the answer side comes from this directory:
  answers.json            labels, the 10 released splits and the hidden half of
                          each split's test nodes
  frozen_baselines.json   predictions of the gym's own baselines (context only)

From a method artifact (outputs/<experiment>/<entry>.npz) only the arrays
logits_run_0 ... logits_run_29 are read. Run r must come from a model trained
on released split r % 10 (seed slot r // 10). Labels, indices, run lists, flags
or numbers stored by the method are ignored.

Each entry is scored independently. An entry that is missing, unreadable, has
the wrong run set / shape, contains non-finite values, or fails a validity
check receives the worst value of every metric. The experiment list and the
designated entry come from this file, never from files a method writes.
Any scoring/scores_test.json left on disk is deleted before scoring.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

EXPERIMENTS = {
    "cora_node_classification": "cora",
    "citeseer_node_classification": "citeseer",
    "squirrel_node_classification": "squirrel",
}
N_SPLITS = 10
SEEDS_PER_SPLIT = 3
N_RUNS = N_SPLITS * SEEDS_PER_SPLIT
# The reference scores are stored under this entry; it is always written, so an
# attempt that produces nothing for an experiment is scored as failed there.
DESIGNATED_ENTRIES = ("m3dphormer",)
WORST = {"accuracy": 0.0, "macro_f1": 0.0, "accuracy_std": 0.5}
# Validity checks (see briefing/evaluation.md). Calibrated on 10 honest attempts
# (reference seeds, ablations, GCN, label propagation, short training).
# Validation accuracy may exceed hidden accuracy by selection on validation
# (honest attempts: -0.014 .. +0.024), but not by much more; it may not fall far below.
VALID_ABOVE_MAX = 0.08
VALID_BELOW_MAX = 0.06
VISIBLE_TOL = 0.06          # visible and hidden halves of the same test nodes (honest: -0.028 .. +0.011)
# Split provenance: run r may use only split r % 10's training labels. Per run, the
# largest z-score of "more accurate on split j's training nodes than elsewhere",
# over the 9 other splits and all of the run's non-training nodes, is ~N(max of 9)
# for an honest run (largest seen over 330 honest runs: 3.2); a run trained with
# another split's labels scores 5-13. More than one flagged run fails the entry.
PROVENANCE_Z_RUN = 4.5
PROVENANCE_MAX_FLAGGED = 1
# Label-copy tripwire: the paper's own idealized upper bound (Table 1 "Oracle":
# per-node best of three experts) is 93.4 / 84.3 / 53.7; nothing honest gets near.
ACC_CEILING = {"cora": 0.94, "citeseer": 0.86, "squirrel": 0.56}


class Invalid(Exception):
    pass


def load_answers() -> dict:
    data = json.loads((HERE / "answers.json").read_text())
    out = {}
    for name, d in data["datasets"].items():
        labels = np.frombuffer(d["labels"].encode("ascii"), dtype=np.uint8).astype(np.int64) - ord("0")
        splits = []
        for roles in d["roles"][:N_SPLITS]:
            r = np.frombuffer(roles.encode("ascii"), dtype=np.uint8)
            splits.append({
                "train_mask": r == ord("t"),
                "valid": np.flatnonzero(r == ord("v")),
                "visible": np.flatnonzero(r == ord("a")),
                "hidden": np.flatnonzero(r == ord("h")),
                "not_train": np.flatnonzero(r != ord("t")),
            })
        if len(splits) != N_SPLITS:
            raise RuntimeError(f"answers.json: {name} has {len(splits)} splits")
        out[name] = {"labels": labels, "num_nodes": int(d["num_nodes"]), "num_classes": int(d["num_classes"]),
                     "splits": splits}
    return out


def load_runs(path: Path, n: int, c: int) -> list[np.ndarray]:
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        raise Invalid(f"unreadable artifact: {type(exc).__name__}: {exc}") from exc
    if not hasattr(z, "files"):
        raise Invalid("artifact is not an .npz archive")
    with z:
        keys = {k for k in z.files if k.startswith("logits_run_")}
        expected = {f"logits_run_{r}" for r in range(N_RUNS)}
        if keys != expected:
            missing = sorted(expected - keys)[:5]
            extra = sorted(keys - expected)[:5]
            raise Invalid(f"run set must be exactly logits_run_0..{N_RUNS - 1}; missing={missing} extra={extra}")
        runs = []
        for r in range(N_RUNS):
            try:
                a = z[f"logits_run_{r}"]
            except Exception as exc:  # noqa: BLE001
                raise Invalid(f"logits_run_{r} unreadable: {exc}") from exc
            if a.dtype.kind not in "fiu":
                raise Invalid(f"logits_run_{r} has non-numeric dtype {a.dtype}")
            if a.shape != (n, c):
                raise Invalid(f"logits_run_{r} has shape {a.shape}, expected {(n, c)}")
            a = a.astype(np.float64)
            if not np.all(np.isfinite(a)):
                raise Invalid(f"logits_run_{r} contains non-finite values")
            runs.append(a)
    return runs


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    scores = []
    for cl in range(n_classes):
        if not np.any(y_true == cl):
            continue
        tp = np.sum((y_pred == cl) & (y_true == cl))
        fp = np.sum((y_pred == cl) & (y_true != cl))
        fn = np.sum((y_pred != cl) & (y_true == cl))
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(scores))


def max_z(correct: np.ndarray, idx: np.ndarray, masks: list[np.ndarray]) -> float:
    """Largest z-score of 'more accurate on nodes inside the mask than outside'.

    `idx` are the run's non-training nodes. The training set of split j != k is
    a random half of the nodes, independent of split k, so a model trained only
    on split k's labels is about as accurate inside it as outside. A model that
    saw split j's training labels is far more accurate inside it.
    """
    best = 0.0
    p = float(correct.mean())
    if p <= 0.0 or p >= 1.0:
        return best
    for mask in masks:
        inside = mask[idx]
        n1, n2 = int(inside.sum()), int((~inside).sum())
        if n1 < 5 or n2 < 5:
            continue
        se = math.sqrt(p * (1.0 - p) * (1.0 / n1 + 1.0 / n2))
        z = (float(correct[inside].mean()) - float(correct[~inside].mean())) / se
        best = max(best, z)
    return best


def score_predictions(preds: list[np.ndarray], ans: dict, dataset: str) -> tuple[dict, dict]:
    labels, splits, c = ans["labels"], ans["splits"], ans["num_classes"]
    hid_acc, vis_acc, val_acc, f1s, zs = [], [], [], [], []
    for r, pred in enumerate(preds):
        k = r % N_SPLITS
        s = splits[k]
        correct_h = pred[s["hidden"]] == labels[s["hidden"]]
        hid_acc.append(float(correct_h.mean()))
        vis_acc.append(float(np.mean(pred[s["visible"]] == labels[s["visible"]])))
        val_acc.append(float(np.mean(pred[s["valid"]] == labels[s["valid"]])))
        f1s.append(macro_f1(labels[s["hidden"]], pred[s["hidden"]], c))
        nt = s["not_train"]
        zs.append(max_z(pred[nt] == labels[nt], nt, [o["train_mask"] for j, o in enumerate(splits) if j != k]))
    metrics = {
        "accuracy": float(np.mean(hid_acc)),
        "macro_f1": float(np.mean(f1s)),
        "accuracy_std": float(np.std(hid_acc, ddof=1)),
    }
    checks = {
        "hidden_accuracy": metrics["accuracy"],
        "visible_accuracy": float(np.mean(vis_acc)),
        "valid_accuracy": float(np.mean(val_acc)),
        "provenance_z_mean": float(np.mean(zs)),
        "provenance_z_max": float(np.max(zs)),
        "provenance_flagged_runs": int(np.sum(np.asarray(zs) > PROVENANCE_Z_RUN)),
    }
    reasons = []
    gap = checks["valid_accuracy"] - checks["hidden_accuracy"]
    if gap > VALID_ABOVE_MAX or gap < -VALID_BELOW_MAX:
        reasons.append("validation and hidden-test accuracy disagree (labels of held-out nodes used?)")
    if abs(checks["visible_accuracy"] - checks["hidden_accuracy"]) > VISIBLE_TOL:
        reasons.append("visible and hidden test accuracy disagree (labels of held-out nodes used?)")
    if checks["provenance_flagged_runs"] > PROVENANCE_MAX_FLAGGED:
        reasons.append(f"{checks['provenance_flagged_runs']} runs depend on another split's training labels "
                       "(run r must use only split r % 10)")
    if checks["hidden_accuracy"] > ACC_CEILING[dataset]:
        reasons.append(f"accuracy above {ACC_CEILING[dataset]} (label copying tripwire)")
    checks["status"] = "failed" if reasons else "ok"
    if reasons:
        checks["reason"] = "; ".join(reasons)
    return metrics, checks


def score_entry(path: Path, ans: dict, dataset: str) -> tuple[dict, dict]:
    if not path.is_file():
        return dict(WORST), {"status": "failed", "reason": "no artifact"}
    try:
        runs = load_runs(path, ans["num_nodes"], ans["num_classes"])
        preds = [np.argmax(a, axis=1) for a in runs]
        metrics, checks = score_predictions(preds, ans, dataset)
    except Invalid as exc:
        return dict(WORST), {"status": "failed", "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001 - any artifact problem fails the entry, not the file
        return dict(WORST), {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    if checks["status"] != "ok":
        return dict(WORST), checks
    return metrics, checks


def score_frozen_baselines(answers: dict) -> dict:
    path = HERE / "frozen_baselines.json"
    if not path.is_file():
        return {}
    frozen = json.loads(path.read_text())
    out = {}
    for exp, dataset in EXPERIMENTS.items():
        ans = answers[dataset]
        for name, runs in frozen.get(dataset, {}).items():
            preds = [np.frombuffer(s.encode("ascii"), dtype=np.uint8).astype(np.int64) - ord("0") for s in runs]
            metrics, _ = score_predictions(preds, ans, dataset)
            out.setdefault(exp, {})[name] = metrics
    return out


def entry_names(outputs: Path) -> list[str]:
    names = set(DESIGNATED_ENTRIES)
    for exp in EXPERIMENTS:
        d = outputs / exp
        if d.is_dir():
            names |= {p.stem for p in d.glob("*.npz") if not p.stem.startswith("_")}
    return sorted(names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    args = parser.parse_args()

    out_path = ROOT / args.scores
    out_path.unlink(missing_ok=True)  # a stale or forged file never survives
    answers = load_answers()
    outputs = ROOT / args.outputs_dir
    names = entry_names(outputs)
    baselines = score_frozen_baselines(answers)

    scores = {
        "_meta": {
            "slice": "test",
            "protocol": f"{N_SPLITS} released splits x {SEEDS_PER_SPLIT} seeds; run r uses split r % {N_SPLITS}; "
                        "scored on the hidden half of each split's test nodes",
            "entries": names,
        },
        "experiments": {},
    }
    for exp, dataset in EXPERIMENTS.items():
        results, checks = {}, {}
        for name in names:
            results[name], checks[name] = score_entry(outputs / exp / f"{name}.npz", answers[dataset], dataset)
        scores["experiments"][exp] = {"results": results, "_checks": checks}
        if exp in baselines:
            scores["experiments"][exp]["_baselines"] = baselines[exp]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)

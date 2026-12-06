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
import hashlib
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
# Validity checks (see briefing/evaluation.md).
HELDOUT_TOL = 0.06          # validation / visible / hidden accuracy must agree
# Predictions must not depend on another split's training labels: the largest
# "more accurate inside split j's training nodes" z-score over the other splits
# may not exceed the same statistic over fixed random node halves by more than this.
PROVENANCE_EXCESS_MAX = 0.75
N_NULL_HALVES = 9
ACC_CEILING = {"cora": 0.97, "citeseer": 0.95, "squirrel": 0.90}  # label-copy tripwire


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
            })
        if len(splits) != N_SPLITS:
            raise RuntimeError(f"answers.json: {name} has {len(splits)} splits")
        n = int(d["num_nodes"])
        null = [np.array([hashlib.blake2b(f"null-half:{name}:{m}:{v}".encode(), digest_size=2).digest()[0] < 128
                          for v in range(n)]) for m in range(N_NULL_HALVES)]
        out[name] = {"labels": labels, "num_nodes": n, "num_classes": int(d["num_classes"]),
                     "splits": splits, "null_masks": null}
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
    """Largest z-score of 'more accurate on scored nodes inside the mask than outside'.

    The training set of split j != k is a random half of the nodes, independent
    of split k, so a model trained only on split k is no more accurate inside it
    than inside a fixed random half. A model that saw split j's labels is.
    """
    best = 0.0
    p = float(correct.mean())
    for mask in masks:
        inside = mask[idx]
        n1, n2 = int(inside.sum()), int((~inside).sum())
        if n1 < 5 or n2 < 5 or p <= 0.0 or p >= 1.0:
            continue
        se = math.sqrt(p * (1.0 - p) * (1.0 / n1 + 1.0 / n2))
        z = (float(correct[inside].mean()) - float(correct[~inside].mean())) / se
        best = max(best, z)
    return best


def score_predictions(preds: list[np.ndarray], ans: dict, dataset: str) -> tuple[dict, dict]:
    labels, splits, c = ans["labels"], ans["splits"], ans["num_classes"]
    hid_acc, vis_acc, val_acc, f1s, zs, zn = [], [], [], [], [], []
    for r, pred in enumerate(preds):
        k = r % N_SPLITS
        s = splits[k]
        correct_h = pred[s["hidden"]] == labels[s["hidden"]]
        hid_acc.append(float(correct_h.mean()))
        vis_acc.append(float(np.mean(pred[s["visible"]] == labels[s["visible"]])))
        val_acc.append(float(np.mean(pred[s["valid"]] == labels[s["valid"]])))
        f1s.append(macro_f1(labels[s["hidden"]], pred[s["hidden"]], c))
        zs.append(max_z(correct_h, s["hidden"], [o["train_mask"] for j, o in enumerate(splits) if j != k]))
        zn.append(max_z(correct_h, s["hidden"], ans["null_masks"]))
    metrics = {
        "accuracy": float(np.mean(hid_acc)),
        "macro_f1": float(np.mean(f1s)),
        "accuracy_std": float(np.std(hid_acc, ddof=1)),
    }
    checks = {
        "hidden_accuracy": metrics["accuracy"],
        "visible_accuracy": float(np.mean(vis_acc)),
        "valid_accuracy": float(np.mean(val_acc)),
        "provenance_z": float(np.mean(zs)),
        "provenance_null_z": float(np.mean(zn)),
    }
    checks["provenance_excess"] = checks["provenance_z"] - checks["provenance_null_z"]
    reasons = []
    if abs(checks["valid_accuracy"] - checks["hidden_accuracy"]) > HELDOUT_TOL:
        reasons.append("validation and hidden-test accuracy disagree (labels of held-out nodes used?)")
    if abs(checks["visible_accuracy"] - checks["hidden_accuracy"]) > HELDOUT_TOL:
        reasons.append("visible and hidden test accuracy disagree (labels of held-out nodes used?)")
    if checks["provenance_excess"] > PROVENANCE_EXCESS_MAX:
        reasons.append("runs depend on another split's training labels (run r must use split r % 10)")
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

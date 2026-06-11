#!/usr/bin/env python3
"""Score the held-out test slice of saved node-classification artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SLICE = "test"
SPLIT_VERSION = "stratified_node_holdout_v1"


def stable_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def accuracy(labels: np.ndarray, logits: np.ndarray, idx: np.ndarray) -> float:
    if idx.size == 0:
        raise ValueError("cannot score an empty evaluation slice")
    return float(np.mean(np.argmax(logits[idx], axis=-1) == labels[idx]))


def macro_f1(labels: np.ndarray, logits: np.ndarray, idx: np.ndarray) -> float:
    if idx.size == 0:
        raise ValueError("cannot score an empty evaluation slice")
    y_true = labels[idx]
    y_pred = np.argmax(logits[idx], axis=-1)
    classes = np.unique(y_true)
    per_class = []
    for class_id in classes:
        true_pos = np.sum((y_pred == class_id) & (y_true == class_id))
        false_pos = np.sum((y_pred == class_id) & (y_true != class_id))
        false_neg = np.sum((y_pred != class_id) & (y_true == class_id))
        denom = (2 * true_pos) + false_pos + false_neg
        per_class.append(0.0 if denom == 0 else (2 * true_pos) / denom)
    return float(np.mean(per_class))


def log_loss(labels: np.ndarray, logits: np.ndarray, idx: np.ndarray) -> float:
    if idx.size == 0:
        raise ValueError("cannot score an empty evaluation slice")
    slice_logits = logits[idx]
    shifted = slice_logits - np.max(slice_logits, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return float(-np.mean(log_probs[np.arange(idx.size), labels[idx]]))


def split_test_indices(
    labels: np.ndarray,
    test_idx: np.ndarray,
    experiment: str,
    run_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Create complementary stratified halves from the paper's held-out nodes."""
    test_idx = np.asarray(test_idx, dtype=np.int64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    for class_id in sorted(np.unique(labels[test_idx]).tolist()):
        class_nodes = test_idx[labels[test_idx] == class_id]
        ordered = sorted(
            (int(node) for node in class_nodes),
            key=lambda node: stable_int(f"{SPLIT_VERSION}:{experiment}:{run_id}:{class_id}:{node}"),
        )
        n_train = len(ordered) // 2
        if len(ordered) % 2:
            n_train += stable_int(f"{SPLIT_VERSION}:{experiment}:{run_id}:{class_id}:odd") % 2
        train_parts.append(np.asarray(ordered[:n_train], dtype=np.int64))
        test_parts.append(np.asarray(ordered[n_train:], dtype=np.int64))

    train_idx = np.sort(np.concatenate(train_parts)) if train_parts else np.asarray([], dtype=np.int64)
    test_idx_out = np.sort(np.concatenate(test_parts)) if test_parts else np.asarray([], dtype=np.int64)
    return train_idx, test_idx_out


def run_ids(data: np.lib.npyio.NpzFile) -> list[str]:
    ids = sorted(
        (key.rsplit("_", 1)[-1] for key in data.files if key.startswith("logits_run_")),
        key=int,
    )
    if not ids:
        raise ValueError("artifact does not contain any logits_run_* arrays")
    return ids


def evaluate_artifact(path: Path, experiment: str) -> dict[str, float]:
    data = np.load(path)
    labels = data["labels"].reshape(-1)
    slice_acc = []
    slice_macro_f1 = []
    slice_log_loss = []
    for run_id in run_ids(data):
        test_idx_key = f"test_idx_run_{run_id}"
        full_test_idx = data[test_idx_key] if test_idx_key in data.files else data["test_idx"]
        _, test_idx = split_test_indices(labels, full_test_idx, experiment, run_id)
        logits = data[f"logits_run_{run_id}"]
        slice_acc.append(accuracy(labels, logits, test_idx))
        slice_macro_f1.append(macro_f1(labels, logits, test_idx))
        slice_log_loss.append(log_loss(labels, logits, test_idx))

    metrics = {
        "accuracy": float(np.mean(slice_acc)),
        "accuracy_std": float(np.std(slice_acc, ddof=1)) if len(slice_acc) > 1 else 0.0,
        "macro_f1": float(np.mean(slice_macro_f1)),
        "log_loss": float(np.mean(slice_log_loss)),
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError(f"{path} produced non-finite metrics: {metrics}")
    return metrics


def reference_experiments() -> list[str]:
    ref_path = ROOT / "scoring" / "reference.json"
    if ref_path.exists():
        data = json.loads(ref_path.read_text())
        experiments = data.get("experiments", {})
        if isinstance(experiments, dict) and experiments:
            return list(experiments.keys())
    outputs_dir = ROOT / "outputs"
    return sorted(path.name for path in outputs_dir.iterdir() if path.is_dir()) if outputs_dir.exists() else []


def selected_experiments(name: str) -> list[str]:
    if name in ("all", "*"):
        train_scores = ROOT / "scoring" / "scores_train.json"
        if train_scores.exists():
            data = json.loads(train_scores.read_text())
            experiments = data.get("experiments", {})
            return [name for name in experiments if not name.startswith("_")]
        experiments = reference_experiments()
        if not experiments:
            raise FileNotFoundError("No experiments found in scores_train.json, scoring/reference.json, or outputs/")
        return experiments
    return [name]


def train_method_filter(experiment: str) -> set[str] | None:
    train_scores = ROOT / "scoring" / "scores_train.json"
    if not train_scores.exists():
        return None
    data = json.loads(train_scores.read_text())
    exp_data = data.get("experiments", {}).get(experiment, {})
    methods = exp_data.get("results", exp_data)
    if not isinstance(methods, dict):
        raise ValueError(f"Malformed train scores for {experiment}: expected method results")
    return {name for name in methods if not name.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="all")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    args = parser.parse_args()

    out_path = ROOT / args.scores
    scores = {
        "_meta": {
            "slice": SLICE,
            "split_version": SPLIT_VERSION,
            "source": "paper held-out nodes, complementary stratified deterministic half",
        },
        "experiments": {},
    }

    for experiment in selected_experiments(args.experiment):
        exp_dir = ROOT / args.outputs_dir / experiment
        if not exp_dir.exists():
            raise FileNotFoundError(f"Missing output directory: {exp_dir}")

        wanted_methods = train_method_filter(experiment)
        if wanted_methods is None:
            npz_paths = sorted(exp_dir.glob("*.npz"))
        else:
            npz_paths = [exp_dir / f"{method}.npz" for method in sorted(wanted_methods)]
            missing = [str(path) for path in npz_paths if not path.exists()]
            if missing:
                raise FileNotFoundError(
                    "Missing prediction artifacts for methods scored on train: " + ", ".join(missing)
                )
        if not npz_paths:
            raise FileNotFoundError(f"No prediction artifacts found in {exp_dir}")

        scores["experiments"][experiment] = {"results": {}}
        for npz_path in npz_paths:
            scores["experiments"][experiment]["results"][npz_path.stem] = evaluate_artifact(
                npz_path,
                experiment,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

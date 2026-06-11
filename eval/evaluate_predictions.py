#!/usr/bin/env python3
"""Evaluate saved node-classification prediction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def accuracy(labels: np.ndarray, logits: np.ndarray, idx: np.ndarray) -> float:
    return float(np.mean(np.argmax(logits[idx], axis=-1) == labels[idx]))


def evaluate_artifact(path: Path) -> dict[str, float]:
    data = np.load(path)
    labels = data["labels"].reshape(-1)
    run_keys = sorted(
        (k for k in data.files if k.startswith("logits_run_")),
        key=lambda key: int(key.rsplit("_", 1)[-1]),
    )
    if not run_keys:
        raise ValueError(f"{path} does not contain any logits_run_* arrays")
    test_acc = []
    for run_key in run_keys:
        run_id = run_key.rsplit("_", 1)[-1]
        test_idx = data[f"test_idx_run_{run_id}"] if f"test_idx_run_{run_id}" in data.files else data["test_idx"]
        test_acc.append(accuracy(labels, data[run_key], test_idx))
    metrics = {
        "accuracy": float(np.mean(test_acc)),
        "accuracy_std": float(np.std(test_acc, ddof=1)) if len(test_acc) > 1 else 0.0,
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError(f"{path} produced non-finite metrics: {metrics}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="cora_node_classification")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()

    exp_dir = ROOT / args.outputs_dir / args.experiment
    out_path = ROOT / args.scores
    npz_paths = sorted(exp_dir.glob("*.npz"))
    if not exp_dir.exists():
        raise FileNotFoundError(f"Missing output directory: {exp_dir}")
    if not npz_paths:
        raise FileNotFoundError(f"No prediction artifacts found in {exp_dir}")

    if out_path.exists():
        scores = json.loads(out_path.read_text())
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {})[args.experiment] = {"results": {}}
    for npz_path in npz_paths:
        method = npz_path.stem
        metrics = evaluate_artifact(npz_path)
        scores["experiments"][args.experiment]["results"][method] = metrics

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

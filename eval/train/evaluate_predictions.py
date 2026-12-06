#!/usr/bin/env python3
"""Visible-slice scorer: score every prediction artifact on disk.

The answers come from eval/train/visible.json (labels and, per released split,
the training, validation and visible-test nodes). From a method artifact
(outputs/<experiment>/<entry>.npz) only logits_run_0 ... logits_run_29 are read;
run r must come from a model trained on released split r % 10 (seed slot
r // 10), using only that split's training labels. Each entry is scored on the
visible half of each split's test nodes and averaged over the 30 runs.

Entries that are missing, malformed or fail a validity check get the worst value
of every metric (same rules as the held-out test). Baseline artifacts under
baseline/outputs/<experiment>/ are scored for context under `_baselines`.
"""

from __future__ import annotations

import argparse
import json
import math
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
DESIGNATED_ENTRIES = ("m3dphormer",)
WORST = {"accuracy": 0.0, "macro_f1": 0.0, "accuracy_std": 0.5}
# Validity checks, same rules as the held-out test (see briefing/evaluation.md).
VAL_OVER_VIS_MAX = 0.08     # validation may exceed visible-test accuracy (selection on validation)
VAL_UNDER_VIS_MAX = 0.06
RUN_Z_FLAG = 4.5            # per-run split-provenance z-score that flags a run
MAX_FLAGGED_RUNS = 1
ACC_CEILING = {"cora": 0.94, "citeseer": 0.86, "squirrel": 0.56}


def read_answers() -> dict:
    data = json.loads((HERE / "visible.json").read_text())
    out = {}
    for name, d in data["datasets"].items():
        labels = np.frombuffer(d["labels"].encode("ascii"), dtype=np.uint8).astype(np.int64) - ord("0")
        splits = []
        for roles in d["roles"][:N_SPLITS]:
            r = np.frombuffer(roles.encode("ascii"), dtype=np.uint8)
            valid, visible = np.flatnonzero(r == ord("v")), np.flatnonzero(r == ord("a"))
            splits.append({
                "train_mask": r == ord("t"),
                "valid": valid,
                "visible": visible,
                "scored": np.sort(np.concatenate([valid, visible])),
            })
        out[name] = {"labels": labels, "n": int(d["num_nodes"]), "c": int(d["num_classes"]), "splits": splits}
    return out


def read_logits(path: Path, n: int, c: int) -> list[np.ndarray]:
    z = np.load(path, allow_pickle=False)
    if not hasattr(z, "files"):
        raise ValueError("artifact is not an .npz archive")
    with z:
        keys = {k for k in z.files if k.startswith("logits_run_")}
        want = {f"logits_run_{r}" for r in range(N_RUNS)}
        if keys != want:
            raise ValueError(f"run set must be exactly logits_run_0..{N_RUNS - 1} "
                             f"(missing {sorted(want - keys)[:5]}, extra {sorted(keys - want)[:5]})")
        runs = []
        for r in range(N_RUNS):
            a = z[f"logits_run_{r}"]
            if a.dtype.kind not in "fiu" or a.shape != (n, c):
                raise ValueError(f"logits_run_{r}: dtype {a.dtype}, shape {a.shape}; expected numeric {(n, c)}")
            a = a.astype(np.float64)
            if not np.all(np.isfinite(a)):
                raise ValueError(f"logits_run_{r} contains non-finite values")
            runs.append(a)
    return runs


def class_f1(y: np.ndarray, p: np.ndarray, c: int) -> float:
    vals = []
    for cl in range(c):
        if not np.any(y == cl):
            continue
        tp = np.sum((p == cl) & (y == cl))
        denom = 2 * tp + np.sum((p == cl) & (y != cl)) + np.sum((p != cl) & (y == cl))
        vals.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(vals))


def largest_z(correct: np.ndarray, idx: np.ndarray, masks: list[np.ndarray]) -> float:
    best, p = 0.0, float(correct.mean())
    if p <= 0.0 or p >= 1.0:
        return 0.0
    for mask in masks:
        m = mask[idx]
        n1, n2 = int(m.sum()), int((~m).sum())
        if n1 < 5 or n2 < 5:
            continue
        se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
        best = max(best, (float(correct[m].mean()) - float(correct[~m].mean())) / se)
    return best


def evaluate(preds: list[np.ndarray], ans: dict, dataset: str) -> tuple[dict, dict]:
    y, splits = ans["labels"], ans["splits"]
    vis, val, f1, zs = [], [], [], []
    for r, p in enumerate(preds):
        k = r % N_SPLITS
        s = splits[k]
        ok = p[s["visible"]] == y[s["visible"]]
        vis.append(float(ok.mean()))
        val.append(float(np.mean(p[s["valid"]] == y[s["valid"]])))
        f1.append(class_f1(y[s["visible"]], p[s["visible"]], ans["c"]))
        sc = s["scored"]
        zs.append(largest_z(p[sc] == y[sc], sc, [o["train_mask"] for j, o in enumerate(splits) if j != k]))
    metrics = {"accuracy": float(np.mean(vis)), "macro_f1": float(np.mean(f1)),
               "accuracy_std": float(np.std(vis, ddof=1))}
    checks = {"visible_accuracy": metrics["accuracy"], "valid_accuracy": float(np.mean(val)),
              "provenance_z_mean": float(np.mean(zs)), "provenance_z_max": float(np.max(zs)),
              "provenance_flagged_runs": int(sum(z > RUN_Z_FLAG for z in zs))}
    problems = []
    diff = checks["valid_accuracy"] - checks["visible_accuracy"]
    if diff > VAL_OVER_VIS_MAX or diff < -VAL_UNDER_VIS_MAX:
        problems.append("validation and visible-test accuracy disagree (labels of held-out nodes used?)")
    if checks["provenance_flagged_runs"] > MAX_FLAGGED_RUNS:
        problems.append(f"{checks['provenance_flagged_runs']} runs depend on another split's training labels "
                        "(run r must use only split r % 10)")
    if checks["visible_accuracy"] > ACC_CEILING[dataset]:
        problems.append(f"accuracy above {ACC_CEILING[dataset]} (label copying tripwire)")
    checks["status"] = "failed" if problems else "ok"
    if problems:
        checks["reason"] = "; ".join(problems)
    return metrics, checks


def score(path: Path, ans: dict, dataset: str) -> tuple[dict, dict]:
    if not path.is_file():
        return dict(WORST), {"status": "failed", "reason": "no artifact"}
    try:
        preds = [np.argmax(a, axis=1) for a in read_logits(path, ans["n"], ans["c"])]
        metrics, checks = evaluate(preds, ans, dataset)
    except Exception as exc:  # noqa: BLE001
        return dict(WORST), {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    return (dict(WORST) if checks["status"] != "ok" else metrics), checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="all")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--baselines-dir", default="baseline/outputs")
    parser.add_argument("--scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    answers = read_answers()
    outputs = ROOT / args.outputs_dir
    if args.experiment in ("all", "*"):
        experiments = dict(EXPERIMENTS)
    elif args.experiment in EXPERIMENTS:
        experiments = {args.experiment: EXPERIMENTS[args.experiment]}
    else:
        raise SystemExit(f"unknown experiment {args.experiment}; choose from {sorted(EXPERIMENTS)}")

    names = set(DESIGNATED_ENTRIES)
    for exp in EXPERIMENTS:
        if (outputs / exp).is_dir():
            names |= {p.stem for p in (outputs / exp).glob("*.npz") if not p.stem.startswith("_")}
    names = sorted(names)

    result = {"_meta": {"slice": "train",
                        "protocol": f"{N_SPLITS} released splits x {SEEDS_PER_SPLIT} seeds; run r uses split r % "
                                    f"{N_SPLITS}; scored on the visible half of each split's test nodes",
                        "entries": names},
              "experiments": {}}
    for exp, dataset in experiments.items():
        res, chk = {}, {}
        for name in names:
            res[name], chk[name] = score(outputs / exp / f"{name}.npz", answers[dataset], dataset)
        block = {"results": res, "_checks": chk}
        bdir = ROOT / args.baselines_dir / exp
        if bdir.is_dir():
            block["_baselines"] = {p.stem: score(p, answers[dataset], dataset)[0] for p in sorted(bdir.glob("*.npz"))}
        result["experiments"][exp] = block

    out = ROOT / args.scores
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

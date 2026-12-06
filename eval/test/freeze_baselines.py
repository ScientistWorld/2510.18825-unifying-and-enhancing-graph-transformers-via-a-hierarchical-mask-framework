#!/usr/bin/env python3
"""Freeze the gym's own baseline predictions into eval/test/frozen_baselines.json.

Run once by the gym builder after scripts/baseline.sh and scripts/ablation.sh
have written baseline/outputs/<experiment>/<name>.npz. Only the argmax class of
each node per run is stored (one digit per node). The hidden test scores these
frozen predictions as context under `_baselines`; they never enter `results`,
so nothing an attempt writes can move them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERIMENTS = {
    "cora_node_classification": "cora",
    "citeseer_node_classification": "citeseer",
    "squirrel_node_classification": "squirrel",
}
BASELINES = ("gcn", "m3dphormer_wo_global")
N_RUNS = 30


def main() -> None:
    out: dict[str, dict[str, list[str]]] = {}
    for exp, dataset in EXPERIMENTS.items():
        for name in BASELINES:
            path = ROOT / "baseline" / "outputs" / exp / f"{name}.npz"
            if not path.is_file():
                print(f"skip missing {path}")
                continue
            with np.load(path, allow_pickle=False) as z:
                runs = []
                for r in range(N_RUNS):
                    pred = np.argmax(z[f"logits_run_{r}"], axis=1)
                    runs.append("".join(str(int(v)) for v in pred))
            out.setdefault(dataset, {})[name] = runs
            print(f"froze {exp}/{name}")
    (HERE / "frozen_baselines.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()

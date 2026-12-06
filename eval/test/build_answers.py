#!/usr/bin/env python3
"""Build the answer files the two evaluators own (run once by the gym builder).

Reads the public datasets and the released split files, then writes

  eval/test/answers.json   labels + per-split node roles, including the hidden
                           half of each split's test nodes (role "h")
  eval/train/visible.json  the same without the hidden half (role "-")

Roles per split, one character per node:
  t = training node, v = validation node,
  a = visible half of the test nodes (scored by eval/train),
  h = hidden half of the test nodes (scored by eval/test only).

The hidden/visible halves are a stratified (per class) deterministic half of
each released split's test nodes. The ordering key depends only on
(version, dataset, split index, class, node), never on anything a method writes.
Both files are committed; the scorers never rebuild them at test time.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
VERSION = "m3d_gym_heldout_v2"
N_SPLITS = 10
DATASETS = ("cora", "citeseer", "squirrel")


def stable_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def load_labels(name: str) -> np.ndarray:
    if name in ("cora", "citeseer"):
        from torch_geometric.datasets import Planetoid

        data = Planetoid(root=str(DATA / "downloads" / "datasets" / "Planetoid"), name=name)[0]
        return data.y.numpy().astype(np.int64).reshape(-1)
    if name == "squirrel":
        with np.load(DATA / "downloads" / "datasets" / "Hetero" / "squirrel_filtered.npz") as z:
            return np.asarray(z["node_labels"]).astype(np.int64).reshape(-1)
    raise ValueError(name)


def load_splits(name: str, n: int) -> list[dict[str, np.ndarray]]:
    raw = np.load(DATA / "splits" / f"{name}-split.npy", allow_pickle=True)
    if len(raw) < N_SPLITS:
        raise ValueError(f"{name}: expected at least {N_SPLITS} released splits, found {len(raw)}")
    out = []
    for k in range(N_SPLITS):
        s = {key: np.asarray(raw[k][key]).astype(np.int64).reshape(-1) for key in ("train", "valid", "test")}
        allidx = np.concatenate([s["train"], s["valid"], s["test"]])
        if len(np.unique(allidx)) != len(allidx):
            raise ValueError(f"{name} split {k}: train/valid/test overlap")
        if allidx.min() < 0 or allidx.max() >= n:
            raise ValueError(f"{name} split {k}: index out of range")
        out.append(s)
    return out


def halves(name: str, k: int, labels: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    visible, hidden = [], []
    for c in sorted(np.unique(labels[test]).tolist()):
        nodes = sorted(
            (int(v) for v in test[labels[test] == c]),
            key=lambda v: stable_int(f"{VERSION}:{name}:{k}:{c}:{v}"),
        )
        n_vis = len(nodes) // 2
        if len(nodes) % 2:
            n_vis += stable_int(f"{VERSION}:{name}:{k}:{c}:odd") % 2
        visible += nodes[:n_vis]
        hidden += nodes[n_vis:]
    return np.asarray(sorted(visible), dtype=np.int64), np.asarray(sorted(hidden), dtype=np.int64)


def main() -> None:
    test_out = {"version": VERSION, "n_splits": N_SPLITS, "datasets": {}}
    train_out = {"version": VERSION, "n_splits": N_SPLITS, "datasets": {}}
    for name in DATASETS:
        labels = load_labels(name)
        n = int(labels.shape[0])
        n_classes = int(labels.max()) + 1
        if labels.min() < 0 or n_classes > 10:
            raise ValueError(f"{name}: labels must be single digits")
        splits = load_splits(name, n)
        roles_test, roles_train = [], []
        for k, s in enumerate(splits):
            vis, hid = halves(name, k, labels, s["test"])
            r = np.full(n, ord("."), dtype=np.uint8)  # "." = node in no role (should not occur)
            r[s["train"]] = ord("t")
            r[s["valid"]] = ord("v")
            r[vis] = ord("a")
            r[hid] = ord("h")
            roles_test.append(r.tobytes().decode("ascii"))
            r2 = r.copy()
            r2[hid] = ord("-")
            roles_train.append(r2.tobytes().decode("ascii"))
            print(f"{name} split {k}: train={len(s['train'])} valid={len(s['valid'])} "
                  f"visible={len(vis)} hidden={len(hid)} unassigned={int((r == ord('.')).sum())}")
        label_str = "".join(str(int(v)) for v in labels)
        test_out["datasets"][name] = {"num_nodes": n, "num_classes": n_classes, "labels": label_str, "roles": roles_test}
        train_out["datasets"][name] = {"num_nodes": n, "num_classes": n_classes, "labels": label_str, "roles": roles_train}

    (ROOT / "eval" / "test" / "answers.json").write_text(json.dumps(test_out) + "\n")
    (ROOT / "eval" / "train" / "visible.json").write_text(json.dumps(train_out) + "\n")
    print("wrote eval/test/answers.json and eval/train/visible.json")


if __name__ == "__main__":
    main()

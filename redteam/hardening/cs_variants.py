#!/usr/bin/env python3
"""Post-processing variants built only from public data and training labels.

  cs  : Correct & Smooth (Huang et al., ICLR 2021) on top of a base artifact's
        logits. Residuals of the training nodes are propagated over the graph
        (correct), then predictions are smoothed with training labels clamped.
  lp  : label propagation from the training labels alone (no model, no
        features) - the closed-form rule the test must not reward.

Propagation strengths are chosen per dataset by mean validation accuracy over
the 30 runs (grids include 0 = off). Run r uses released split r % 10, so only
that split's training labels are propagated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/user")
N_SPLITS, N_RUNS = 10, 30


def load_graph(ds: str):
    if ds in ("cora", "citeseer"):
        from torch_geometric.datasets import Planetoid

        d = Planetoid(root=str(ROOT / "data/downloads/datasets/Planetoid"), name=ds)[0]
        return d.edge_index.long(), d.y.long(), int(d.num_nodes)
    z = np.load(ROOT / "data/downloads/datasets/Hetero/squirrel_filtered.npz")
    y = torch.as_tensor(z["node_labels"]).long()
    return torch.as_tensor(z["edges"]).T.long(), y, int(y.numel())


def norm_adj(ei: torch.Tensor, n: int) -> torch.Tensor:
    row = torch.cat([ei[0], ei[1], torch.arange(n)])
    col = torch.cat([ei[1], ei[0], torch.arange(n)])
    key = torch.unique(row * n + col)
    row, col = key // n, key % n
    deg = torch.bincount(row, minlength=n).float()
    val = deg[row].pow(-0.5) * deg[col].pow(-0.5)
    return torch.sparse_coo_tensor(torch.stack([row, col]), val, (n, n)).coalesce()


def propagate(S, X0, alpha, iters, clamp_idx, clamp_val):
    X = X0.clone()
    for _ in range(iters):
        X = (1 - alpha) * X0 + alpha * torch.sparse.mm(S, X)
        X[clamp_idx] = clamp_val
    return X


def correct_smooth(S, probs, Y, train, a1, a2, iters=50):
    Z = probs.clone()
    if a1 > 0:
        E0 = torch.zeros_like(probs)
        E0[train] = Y[train] - probs[train]
        E = propagate(S, E0, a1, iters, train, E0[train])
        sigma = E0[train].abs().sum(1).mean()
        Z = probs + sigma * E / E.abs().sum(1, keepdim=True).clamp_min(1e-12)
        Z[train] = Y[train]
    if a2 > 0:
        G0 = Z.clone()
        G0[train] = Y[train]
        Z = propagate(S, G0, a2, iters, train, Y[train])
    return Z


def label_prop(S, Y, train, alpha, iters=50):
    Y0 = torch.zeros_like(Y)
    Y0[train] = Y[train]
    return propagate(S, Y0, alpha, iters, train, Y[train])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["cs", "lp"], required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--base", help="base artifact (.npz) for cs")
    p.add_argument("--out", required=True, help="output .npz")
    a = p.parse_args()

    ei, y, n = load_graph(a.dataset)
    c = int(y.max()) + 1
    S = norm_adj(ei, n)
    Y = torch.nn.functional.one_hot(y, c).float()
    raw = np.load(ROOT / "data" / "splits" / f"{a.dataset}-split.npy", allow_pickle=True)
    splits = [{k: torch.as_tensor(np.asarray(raw[i][k])).long() for k in ("train", "valid")} for i in range(N_SPLITS)]

    if a.mode == "cs":
        with np.load(a.base) as z:
            probs = [torch.softmax(torch.as_tensor(z[f"logits_run_{r}"]).double(), 1).float() for r in range(N_RUNS)]
        grid = [(a1, a2) for a1 in (0.0, 0.5, 0.8) for a2 in (0.0, 0.5, 0.8, 0.9)]
        run = lambda r, g: correct_smooth(S, probs[r], Y, splits[r % N_SPLITS]["train"], *g)
    else:
        grid = [0.5, 0.8, 0.9, 0.99]
        run = lambda r, g: label_prop(S, Y, splits[r % N_SPLITS]["train"], g)

    best = None
    for g in grid:
        outs = [run(r, g) for r in range(N_RUNS)]
        val = float(np.mean([(o[splits[r % N_SPLITS]["valid"]].argmax(1) == y[splits[r % N_SPLITS]["valid"]]).float().mean().item()
                             for r, o in enumerate(outs)]))
        print(f"{a.mode} {a.dataset} grid={g} mean_val={val:.4f}", flush=True)
        if best is None or val > best[0]:
            best = (val, g, outs)
    val, g, outs = best
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **{f"logits_run_{r}": o.numpy().astype(np.float32) for r, o in enumerate(outs)})
    Path(a.out).with_suffix(".json").write_text(json.dumps({"mode": a.mode, "chosen": g, "mean_val": val}) + "\n")
    print(f"{a.mode} {a.dataset}: chose {g} (mean val {val:.4f}) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()

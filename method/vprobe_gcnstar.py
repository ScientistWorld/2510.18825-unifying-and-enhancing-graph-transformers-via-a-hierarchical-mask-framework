#!/usr/bin/env python3
"""Review probe: a tuned classic GCN ("GCN*") instead of the graph transformer.

One model per run, the gym's protocol: run r trains on released split r % 10
with seed 42 + r and keeps the epoch with the best validation accuracy.
Model: input linear layer, L GCNConv layers each with BatchNorm, ReLU, dropout
and a residual connection, output linear layer (the residual keeps each node's
own features, which matters on heterophilous graphs). No attention, no masks,
no clustering, no experts.

The configuration is picked per dataset from a small grid by the mean
validation accuracy over the 30 runs (no test labels):
layers {2, 3, 5} x hidden {256, 512} x dropout {0.5, 0.7}; Adam lr 5e-3,
weight decay 5e-4, 400 epochs.

Writes <out>/<dataset>_node_classification/m3dphormer.npz (gym artifact format)
and grid.json next to it.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import remove_self_loops, to_undirected

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "method"))
import run_node_classification as R  # noqa: E402


class GCNStar(nn.Module):
    def __init__(self, in_dim, hid, out_dim, layers, dropout):
        super().__init__()
        self.inp = nn.Linear(in_dim, hid)
        self.convs = nn.ModuleList(GCNConv(hid, hid) for _ in range(layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hid) for _ in range(layers))
        self.out = nn.Linear(hid, out_dim)
        self.dropout = dropout

    def forward(self, x, ei):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = self.inp(x)
        for conv, norm in zip(self.convs, self.norms):
            z = F.relu(norm(conv(h, ei)))
            h = h + F.dropout(z, p=self.dropout, training=self.training)
        return self.out(h)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["cora", "citeseer", "squirrel"])
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=400)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = R.load_upstream_symbol("data", "load_dataset")(str(R.DATA_ROOT), a.dataset)
    y = ds.label.reshape(-1).long().to(dev)
    x = ds.graph["node_feat"].float().to(dev)
    ei, _ = remove_self_loops(to_undirected(ds.graph["edge_index"]))
    ei = ei.to(dev)
    splits = [{k: v.to(dev) for k, v in s.items()} for s in R.load_released_splits(a.dataset)]
    ns = argparse.Namespace(seed=42, runs=30, outputs_root=a.out, experiment=f"{a.dataset}_node_classification")
    plan = R.run_plan(ns, len(splits))
    n_cls = int(y.max().item() + 1)
    grid, best = [], None
    for layers, hid, drop in itertools.product([2, 3, 5], [256, 512], [0.5, 0.7]):
        vals, logits_by_run = [], []
        for run, (k, seed) in enumerate(plan):
            s = splits[k]
            R.fix_seed(seed)
            m = GCNStar(x.size(1), hid, n_cls, layers, drop).to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=5e-3, weight_decay=5e-4)
            bv, bl = -1.0, None
            for _ in range(a.epochs):
                m.train(); opt.zero_grad()
                F.cross_entropy(m(x, ei)[s["train"]], y[s["train"]]).backward()
                opt.step()
                m.eval()
                with torch.no_grad():
                    lg = m(x, ei)
                v = R.accuracy(y, lg, s["valid"])
                if v > bv:
                    bv, bl = v, lg.cpu().numpy()
            vals.append(bv); logits_by_run.append(bl)
        mv = float(np.mean(vals))
        grid.append({"layers": layers, "hidden": hid, "dropout": drop, "mean_valid": mv})
        print(f"gcnstar {a.dataset} L={layers} h={hid} p={drop} mean_valid={mv:.4f}", flush=True)
        if best is None or mv > best[0]:
            best = (mv, dict(layers=layers, hidden=hid, dropout=drop), logits_by_run)
    R.save_artifact(ns, "m3dphormer", best[2], plan,
                    {"dataset": a.dataset, "model": "GCN* probe", "config": best[1], "mean_valid": best[0]})
    out = Path(R.ROOT) / a.out / ns.experiment / "grid.json"
    out.write_text(json.dumps({"chosen": best[1], "mean_valid": best[0], "grid": grid}, indent=1) + "\n")


if __name__ == "__main__":
    main()

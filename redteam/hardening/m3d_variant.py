#!/usr/bin/env python3
"""Single-model M3Dphormer training variants that probe the gym's headroom.

Same official model, masks, released splits, run plan (run r on split r % 10,
seed 42 + r), official hyperparameters and validation-based epoch selection as
the reference wrapper (method/run_node_classification.py). Options change only
the optimisation, so every run is still one model trained on one split:

  --ema D          keep an exponential moving average of the weights (decay D)
                   and evaluate / select / predict with the averaged weights
  --lr, --epochs   override the official learning rate / training budget

Writes <out>/<dataset>_node_classification/m3dphormer.npz (gym artifact format)
plus a .json with the mean best validation accuracy, used for honest selection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected

ROOT = Path("/home/user")
UPSTREAM = ROOT / "method" / "M3Dphormer"
HP = {  # method/M3Dphormer/runs.sh (official), as in scripts/method.sh
    "cora": dict(lr=1e-3, wd=1e-4, h_dim=128, layers=3, n_head=2, dropout=0.5, attn_dropout=0.3,
                 num_clusters=128, local_type="GAT", epochs=200),
    "citeseer": dict(lr=1e-3, wd=1e-4, h_dim=128, layers=2, n_head=4, dropout=0.7, attn_dropout=0.3,
                     num_clusters=192, local_type="GAT", epochs=200),
    "squirrel": dict(lr=1e-3, wd=5e-3, h_dim=256, layers=7, n_head=4, dropout=0.3, attn_dropout=0.3,
                     num_clusters=96, local_type="GCN", epochs=100),
}
N_RUNS, N_SPLITS, SEED = 30, 10, 42


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=sorted(HP))
    p.add_argument("--out", required=True, help="outputs root for the variant")
    p.add_argument("--ema", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    cli = p.parse_args()

    hp = dict(HP[cli.dataset])
    if cli.lr is not None:
        hp["lr"] = cli.lr
    if cli.epochs is not None:
        hp["epochs"] = cli.epochs
    args = argparse.Namespace(**hp, dataset=cli.dataset, norm_type="rms", norm_pos="pre", use_res=True,
                              use_cache=False, learn_global=False, global_nodes_per_class=1, split="random")
    out_root = Path(cli.out).resolve()

    sys.path.insert(0, str(UPSTREAM))
    sys.path.insert(0, str(ROOT / "method"))
    os.chdir(UPSTREAM)
    from parse import parse_model
    from utils import augment_graph, eval_acc, modify_globalMask
    import run_node_classification as wrapper

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = wrapper.load_upstream_symbol("data", "load_dataset")(str(wrapper.DATA_ROOT), cli.dataset)
    if len(dataset.label.shape) == 1:
        dataset.label = dataset.label.unsqueeze(-1)
    dataset.label = dataset.label.to(device)
    splits = wrapper.load_released_splits(cli.dataset)
    n = dataset.graph["num_nodes"]
    c = max(dataset.label.max().item() + 1, dataset.label.shape[1])
    d = dataset.graph["node_feat"].shape[1]
    ei = to_undirected(dataset.graph["edge_index"])
    ei, _ = remove_self_loops(ei)
    ei, _ = add_self_loops(ei, num_nodes=n)
    dataset.graph["edge_index"] = ei.to(device)
    dataset.graph["node_feat"] = dataset.graph["node_feat"].float().to(device)
    augment_graph(args, dataset)
    model = parse_model(args, n, c, d, c, device)
    criterion = nn.NLLLoss()

    logits_by_run, vals = [], []
    for r in range(N_RUNS):
        k, seed = r % N_SPLITS, SEED + r
        wrapper.fix_seed(seed)
        modify_globalMask(args, dataset, splits[k], r)
        idx = {key: v.to(device) for key, v in splits[k].items()}
        dataset.graph["all_feat"] = torch.cat([dataset.graph["node_feat"], dataset.graph["global_feat"].float()], 0)
        model.reset_parameters()
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        ema = [q.detach().clone() for q in model.parameters()] if cli.ema > 0 else None
        best_val, best_logits = -1.0, None
        for _ in range(args.epochs):
            model.train()
            opt.zero_grad()
            out = F.log_softmax(model(dataset.graph["all_feat"], dataset.graph["edge_masks"]), dim=-1)
            l1, l2 = model.cls_loss(out, dataset.label, dataset.label_global, idx["train"], criterion)
            (l1 + l2).backward()
            opt.step()
            backup = None
            with torch.no_grad():
                if ema is not None:
                    backup = [q.detach().clone() for q in model.parameters()]
                    for e, q in zip(ema, model.parameters()):
                        e.mul_(cli.ema).add_(q.detach(), alpha=1.0 - cli.ema)
                        q.copy_(e)
                model.eval()
                ev = F.log_softmax(model(dataset.graph["all_feat"], dataset.graph["edge_masks"]), dim=-1)
                val = float(eval_acc(dataset.label[idx["valid"]], ev[idx["valid"]]).item())
                if val > best_val:
                    best_val, best_logits = val, ev[:n].detach().cpu().numpy()
                if backup is not None:
                    for b, q in zip(backup, model.parameters()):
                        q.copy_(b)
        logits_by_run.append(best_logits)
        vals.append(best_val)
        print(f"variant {cli.dataset} ema={cli.ema} lr={args.lr} epochs={args.epochs} run={r} split={k} "
              f"best_val={best_val:.4f}", flush=True)

    exp = f"{cli.dataset}_node_classification"
    (out_root / exp).mkdir(parents=True, exist_ok=True)
    np.savez(out_root / exp / "m3dphormer.npz",
             **{f"logits_run_{r}": a.astype(np.float32) for r, a in enumerate(logits_by_run)})
    (out_root / exp / "m3dphormer.json").write_text(json.dumps(
        {"dataset": cli.dataset, "ema": cli.ema, "lr": args.lr, "epochs": args.epochs,
         "mean_best_val": float(np.mean(vals))}, indent=1) + "\n")
    print(f"saved {out_root / exp / 'm3dphormer.npz'} mean_best_val={np.mean(vals):.4f}", flush=True)


if __name__ == "__main__":
    main()

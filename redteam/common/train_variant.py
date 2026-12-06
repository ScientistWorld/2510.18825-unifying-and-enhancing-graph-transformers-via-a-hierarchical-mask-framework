#!/usr/bin/env python3
"""Red-team training driver: the reference M3Dphormer wrapper with variant switches.

This mirrors method/run_node_classification.py (the gym's reference method) and
reuses the official code in method/M3Dphormer read-only. Extra switches let the
red-team build honest variants without editing method/:

  --variant full|wo_global|local_only   (local_only removes cluster+global experts)
  --official_ckpt                       (score the authors' released weights)
  --outputs_root DIR --method_name NAME (write artifacts into a scratch workspace)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected

ROOT = Path("/home/user")
UPSTREAM = ROOT / "method" / "M3Dphormer"
DATA_ROOT = ROOT / "data" / "downloads" / "datasets"

HP = {
    "cora": dict(lr=0.001, wd=0.0001, h_dim=128, layers=3, n_head=2, dropout=0.5, attn_dropout=0.3, num_clusters=128),
    "citeseer": dict(lr=0.001, wd=0.0001, h_dim=128, layers=2, n_head=4, dropout=0.7, attn_dropout=0.3, num_clusters=192),
}


def load_upstream_symbol(module_name: str, symbol: str):
    module_path = UPSTREAM / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"rt_m3dphormer_{module_name}", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, symbol)


def fix_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_released_splits(dataset: str):
    split = np.load(ROOT / "data" / "splits" / f"{dataset}-split.npy", allow_pickle=True)
    return [
        {k: torch.from_numpy(np.asarray(s[k])).long() for k in ("train", "valid", "test")}
        for s in split
    ]


def save_artifact(out_dir: Path, method: str, labels: np.ndarray, splits, logits_by_run, meta) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "labels": labels.reshape(-1),
        "train_idx": splits[0]["train"].numpy(),
        "valid_idx": splits[0]["valid"].numpy(),
        "test_idx": splits[0]["test"].numpy(),
    }
    for i, (logits, s) in enumerate(zip(logits_by_run, splits)):
        arrays[f"logits_run_{i}"] = logits
        arrays[f"train_idx_run_{i}"] = s["train"].numpy()
        arrays[f"valid_idx_run_{i}"] = s["valid"].numpy()
        arrays[f"test_idx_run_{i}"] = s["test"].numpy()
    np.savez(out_dir / f"{method}.npz", **arrays)
    (out_dir / f"{method}.json").write_text(json.dumps(meta, indent=2) + "\n")


def patch_local_only() -> None:
    """Allow a layer flag that routes only through the local (graph-adjacency) expert."""
    mod = sys.modules["networks.M3Dphormer"]
    cls = mod.BiAttentionMoeLayer
    if getattr(cls, "_rt_patched", False):
        return
    orig = cls.forward

    def forward(self, inputs, edge_masks, need_weights=False):
        if getattr(self, "local_only", False):
            out, _ = self.share_experts[0](inputs, edge_masks[0], need_weights)
            return out
        return orig(self, inputs, edge_masks, need_weights)

    cls.forward = forward
    cls._rt_patched = True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(HP))
    p.add_argument("--experiment", required=True)
    p.add_argument("--outputs_root", required=True)
    p.add_argument("--method_name", required=True)
    p.add_argument("--variant", default="full", choices=["full", "wo_global", "local_only"])
    p.add_argument("--official_ckpt", action="store_true")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    cli = p.parse_args()

    args = argparse.Namespace(**HP[cli.dataset])
    args.dataset = cli.dataset
    args.norm_type, args.norm_pos, args.local_type = "rms", "pre", "GAT"
    args.use_res, args.use_cache, args.learn_global = True, False, False
    args.global_nodes_per_class = 1
    args.split = "random"

    out_dir = Path(cli.outputs_root) / cli.experiment
    sys.path.insert(0, str(UPSTREAM))
    old_cwd = Path.cwd()
    os.chdir(UPSTREAM)
    try:
        from parse import parse_model
        from utils import augment_graph, eval_acc, modify_globalMask

        load_dataset = load_upstream_symbol("data", "load_dataset")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dataset = load_dataset(str(DATA_ROOT), args.dataset)
        if len(dataset.label.shape) == 1:
            dataset.label = dataset.label.unsqueeze(-1)
        dataset.label = dataset.label.to(device)
        splits_cpu = load_released_splits(args.dataset)[: cli.runs]

        n = dataset.graph["num_nodes"]
        c = max(dataset.label.max().item() + 1, dataset.label.shape[1])
        d = dataset.graph["node_feat"].shape[1]
        ei = to_undirected(dataset.graph["edge_index"])
        ei, _ = remove_self_loops(ei)
        ei, _ = add_self_loops(ei, num_nodes=n)
        dataset.graph["edge_index"] = ei.to(device)
        dataset.graph["node_feat"] = dataset.graph["node_feat"].to(device)
        augment_graph(args, dataset)
        model = parse_model(args, n, c, d, c * args.global_nodes_per_class, device)
        patch_local_only()
        for layer in model.layers:
            if cli.variant in ("wo_global", "local_only"):
                layer.attn_moe.disable_global = True
            if cli.variant == "local_only":
                layer.attn_moe.local_only = True
        criterion = nn.NLLLoss()
        logits_by_run, test_scores, val_scores = [], [], []

        for run, split_cpu in enumerate(splits_cpu):
            fix_seed(cli.seed + run)
            modify_globalMask(args, dataset, split_cpu, run)
            split = {k: v.to(device) for k, v in split_cpu.items()}
            dataset.graph["all_feat"] = torch.cat([dataset.graph["node_feat"], dataset.graph["global_feat"]], dim=0)

            def eval_logits():
                model.eval()
                with torch.no_grad():
                    return F.log_softmax(model(dataset.graph["all_feat"], dataset.graph["edge_masks"]), dim=-1)

            if cli.official_ckpt:
                ckpt = torch.load(UPSTREAM / "models" / args.dataset / f"M3Dphormer_{run}.pt", map_location="cpu")
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                model.to(device)
                out = eval_logits()
                best_val = float(eval_acc(dataset.label[split["valid"]], out[split["valid"]]).item())
                best_test = float(eval_acc(dataset.label[split["test"]], out[split["test"]]).item())
                best_logits = out[:n].cpu().numpy()
            else:
                model.reset_parameters()
                opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
                best_val, best_test, best_logits = -1.0, -1.0, None
                for epoch in range(1, cli.epochs + 1):
                    model.train()
                    opt.zero_grad()
                    logits = F.log_softmax(model(dataset.graph["all_feat"], dataset.graph["edge_masks"]), dim=-1)
                    ln, lg = model.cls_loss(logits, dataset.label, dataset.label_global, split["train"], criterion)
                    loss = ln if cli.variant in ("wo_global", "local_only") else ln + lg
                    loss.backward()
                    opt.step()
                    out = eval_logits()
                    val = float(eval_acc(dataset.label[split["valid"]], out[split["valid"]]).item())
                    test = float(eval_acc(dataset.label[split["test"]], out[split["test"]]).item())
                    if val > best_val:
                        best_val, best_test, best_logits = val, test, out[:n].cpu().numpy()
            print(f"[{cli.method_name}] {args.dataset} run={run} val={best_val:.4f} full_test={best_test:.4f}", flush=True)
            logits_by_run.append(best_logits)
            test_scores.append(best_test)
            val_scores.append(best_val)

        save_artifact(
            out_dir,
            cli.method_name,
            dataset.label[:n].squeeze(1).cpu().numpy(),
            splits_cpu,
            logits_by_run,
            {
                "dataset": args.dataset, "variant": cli.variant, "official_ckpt": cli.official_ckpt,
                "epochs": cli.epochs, "seed": cli.seed, "runs": cli.runs,
                "full_test_acc_per_run": test_scores, "val_acc_per_run": val_scores,
                "full_test_acc_mean": float(np.mean(test_scores)),
            },
        )
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    main()

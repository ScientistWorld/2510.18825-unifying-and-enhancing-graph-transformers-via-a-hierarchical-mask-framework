#!/usr/bin/env python3
"""Run the paper method (M3Dphormer) or a baseline and save prediction artifacts.

The M3Dphormer path uses the official implementation in method/M3Dphormer
(hierarchical local / cluster / label-global masks, bi-level expert routing,
dual dense/sparse attention) with the official per-dataset hyperparameters.
The evaluator lives in eval/ and only reads the saved logits.

Protocol: run r (r = 0 .. runs-1) trains on released split r % 10 with seed
seed + r, selects the epoch with the best validation accuracy, and saves the
logits of all real nodes at that epoch as logits_run_<r>.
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
from torch_geometric.nn import GCNConv
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "method" / "M3Dphormer"
DATA_ROOT = ROOT / "data" / "downloads" / "datasets"


def load_upstream_symbol(module_name: str, symbol: str):
    module_path = UPSTREAM / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"m3dphormer_{module_name}", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {module_path}")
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


def load_released_splits(dataset: str) -> list[dict[str, torch.Tensor]]:
    split_path = ROOT / "data" / "splits" / f"{dataset}-split.npy"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing released split file: {split_path}")
    split = np.load(split_path, allow_pickle=True)
    return [
        {k: torch.from_numpy(np.asarray(s[k])).long() for k in ("train", "valid", "test")}
        for s in split
    ]


N_SPLITS = 10  # the gym protocol uses the first 10 released splits


def run_plan(args: argparse.Namespace, n_available: int) -> list[tuple[int, int]]:
    """(split index, seed) for every run: run r uses split r % 10 and seed + r."""
    if n_available < N_SPLITS:
        raise ValueError(f"need {N_SPLITS} released splits, found {n_available}")
    return [(r % N_SPLITS, args.seed + r) for r in range(args.runs)]


def accuracy(labels: torch.Tensor, logits: torch.Tensor, idx: torch.Tensor) -> float:
    return float((logits[idx].argmax(dim=-1) == labels[idx]).float().mean().item())


def save_artifact(args: argparse.Namespace, name: str, logits_by_run: list[np.ndarray],
                  plan: list[tuple[int, int]], metadata: dict) -> None:
    out_dir = ROOT / args.outputs_root / args.experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {f"logits_run_{r}": logits.astype(np.float32) for r, logits in enumerate(logits_by_run)}
    np.savez(out_dir / f"{name}.npz", **arrays)
    summary = {
        "experiment": args.experiment,
        "entry": name,
        "artifact": str((out_dir / f"{name}.npz").relative_to(ROOT)),
        "runs": [{"run": r, "split": k, "seed": s} for r, (k, s) in enumerate(plan)],
        "metadata": metadata,
    }
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"saved {out_dir / f'{name}.npz'}", flush=True)


def patch_local_only() -> None:
    """Variant switch: route every layer through the local (adjacency) expert only."""
    mod = sys.modules["networks.M3Dphormer"]
    cls = mod.BiAttentionMoeLayer
    if getattr(cls, "_local_only_patched", False):
        return
    orig = cls.forward

    def forward(self, inputs, edge_masks, need_weights=False):
        if getattr(self, "local_only", False):
            out, _ = self.share_experts[0](inputs, edge_masks[0], need_weights)
            return out
        return orig(self, inputs, edge_masks, need_weights)

    cls.forward = forward
    cls._local_only_patched = True


def run_m3dphormer(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(UPSTREAM))
    old_cwd = Path.cwd()
    os.chdir(UPSTREAM)
    try:
        (UPSTREAM / "splits").mkdir(exist_ok=True)
        split_src = ROOT / "data" / "splits" / f"{args.dataset}-split.npy"
        split_dst = UPSTREAM / "splits" / f"{args.dataset}-split.npy"
        if split_src.exists() and not split_dst.exists():
            split_dst.write_bytes(split_src.read_bytes())
        (UPSTREAM / "AugEdges").mkdir(exist_ok=True)
        (UPSTREAM / "AugEdges_b").mkdir(exist_ok=True)

        from parse import parse_model
        from utils import augment_graph, eval_acc, modify_globalMask

        load_dataset = load_upstream_symbol("data", "load_dataset")
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        dataset = load_dataset(str(DATA_ROOT), args.dataset)
        if len(dataset.label.shape) == 1:
            dataset.label = dataset.label.unsqueeze(-1)
        dataset.label = dataset.label.to(device)

        splits_cpu = load_released_splits(args.dataset)
        plan = run_plan(args, len(splits_cpu))

        n = dataset.graph["num_nodes"]
        c = max(dataset.label.max().item() + 1, dataset.label.shape[1])
        d = dataset.graph["node_feat"].shape[1]
        dataset.graph["edge_index"] = to_undirected(dataset.graph["edge_index"])
        dataset.graph["edge_index"], _ = remove_self_loops(dataset.graph["edge_index"])
        dataset.graph["edge_index"], _ = add_self_loops(dataset.graph["edge_index"], num_nodes=n)
        dataset.graph["edge_index"] = dataset.graph["edge_index"].to(device)
        dataset.graph["node_feat"] = dataset.graph["node_feat"].float().to(device)

        # Official preprocessing: METIS cluster virtual nodes (cached AugEdges file
        # from the official release) plus label-semantic global virtual nodes.
        augment_graph(args, dataset)
        model = parse_model(args, n, c, d, c * args.global_nodes_per_class, device)
        patch_local_only()
        for layer in model.layers:
            if args.variant in ("wo_global", "local_only"):
                layer.attn_moe.disable_global = True
            if args.variant == "local_only":
                layer.attn_moe.local_only = True
        criterion = nn.NLLLoss()
        logits_by_run: list[np.ndarray] = []
        val_scores: list[float] = []

        for run, (k, seed) in enumerate(plan):
            split_idx_cpu = splits_cpu[k]
            fix_seed(seed)
            # The official global-mask helper builds label-semantic virtual nodes
            # from the training nodes of this split (CPU tensors).
            modify_globalMask(args, dataset, split_idx_cpu, run)
            split_idx = {key: v.to(device) for key, v in split_idx_cpu.items()}
            dataset.graph["all_feat"] = torch.cat(
                [dataset.graph["node_feat"], dataset.graph["global_feat"].float()], dim=0
            )
            model.reset_parameters()
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
            best_val, best_logits = -1.0, None
            for epoch in range(1, args.epochs + 1):
                model.train()
                optimizer.zero_grad()
                logits = F.log_softmax(model(dataset.graph["all_feat"], dataset.graph["edge_masks"]), dim=-1)
                loss_nodes, loss_global = model.cls_loss(
                    logits, dataset.label, dataset.label_global, split_idx["train"], criterion
                )
                loss = loss_nodes if args.variant in ("wo_global", "local_only") else loss_nodes + loss_global
                loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    eval_logits = F.log_softmax(
                        model(dataset.graph["all_feat"], dataset.graph["edge_masks"]), dim=-1
                    )
                    val = float(eval_acc(dataset.label[split_idx["valid"]], eval_logits[split_idx["valid"]]).item())
                if val > best_val:
                    best_val = val
                    best_logits = eval_logits[:n].detach().cpu().numpy()
                if epoch % args.display_step == 0:
                    print(f"m3dphormer[{args.variant}] {args.dataset} run={run} split={k} epoch={epoch} "
                          f"val={val:.4f} best_val={best_val:.4f}", flush=True)
            assert best_logits is not None
            logits_by_run.append(best_logits)
            val_scores.append(best_val)
            print(f"m3dphormer[{args.variant}] {args.dataset} run={run} split={k} seed={seed} "
                  f"best_val={best_val:.4f}", flush=True)

        name = args.name or ("m3dphormer" if args.variant == "full" else f"m3dphormer_{args.variant}")
        save_artifact(args, name, logits_by_run, plan, {
            "dataset": args.dataset, "variant": args.variant, "epochs": args.epochs,
            "num_clusters": args.num_clusters, "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
            "val_accuracy_mean": float(np.mean(val_scores)),
            "implements": "M3Dphormer local/cluster/global masks with bi-level routing and dual attention",
        })
    finally:
        os.chdir(old_cwd)


class GCN(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


def run_gcn(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    load_dataset = load_upstream_symbol("data", "load_dataset")
    dataset = load_dataset(str(DATA_ROOT), args.dataset)
    labels = dataset.label.reshape(-1).long().to(device)
    x = dataset.graph["node_feat"].float().to(device)
    edge_index = to_undirected(dataset.graph["edge_index"])
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = edge_index.to(device)
    splits = [{k: v.to(device) for k, v in s.items()} for s in load_released_splits(args.dataset)]
    plan = run_plan(args, len(splits))
    logits_by_run: list[np.ndarray] = []
    for run, (k, seed) in enumerate(plan):
        split_idx = splits[k]
        fix_seed(seed)
        model = GCN(x.size(1), args.h_dim, int(labels.max().item() + 1), args.dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        best_val, best_logits = -1.0, None
        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            logits = model(x, edge_index)
            F.cross_entropy(logits[split_idx["train"]], labels[split_idx["train"]]).backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                eval_logits = model(x, edge_index)
                val = accuracy(labels, eval_logits, split_idx["valid"])
            if val > best_val:
                best_val, best_logits = val, eval_logits.detach().cpu().numpy()
        assert best_logits is not None
        logits_by_run.append(best_logits)
        print(f"gcn {args.dataset} run={run} split={k} seed={seed} best_val={best_val:.4f}", flush=True)
    save_artifact(args, args.name or "gcn", logits_by_run, plan,
                  {"dataset": args.dataset, "epochs": args.epochs, "model": "2-layer PyG GCN"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["m3dphormer", "gcn"], required=True)
    parser.add_argument("--experiment", default="cora_node_classification")
    parser.add_argument("--dataset", default="cora", choices=["cora", "citeseer", "squirrel"])
    parser.add_argument("--outputs_root", default="outputs")
    parser.add_argument("--name", default=None, help="artifact name (file stem); default from method/variant")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--display_step", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--h_dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--n_head", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--attn_dropout", type=float, default=0.3)
    parser.add_argument("--norm_type", default="rms")
    parser.add_argument("--norm_pos", default="pre")
    parser.add_argument("--local_type", default="GAT")
    parser.add_argument("--num_clusters", type=int, default=128)
    parser.add_argument("--global_nodes_per_class", type=int, default=1)
    parser.add_argument("--variant", choices=["full", "wo_global", "local_only"], default="full")
    parser.add_argument("--learn_global", action="store_true")
    parser.add_argument("--use_cache", action="store_true")
    parser.add_argument("--use_res", action="store_true")
    parser.add_argument("--split", default="random")
    parser.add_argument("--metric", default="acc")
    args = parser.parse_args()

    if args.method == "m3dphormer":
        run_m3dphormer(args)
    else:
        run_gcn(args)


if __name__ == "__main__":
    main()

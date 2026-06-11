#!/usr/bin/env python3
"""Run the paper method or a baseline and save prediction artifacts.

The M3Dphormer path uses the official implementation in method/M3Dphormer.
The evaluator intentionally lives in eval/ and only reads the artifacts saved
here, so future methods can be swapped in without importing this file.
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
from torch_geometric.datasets import Planetoid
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
    out = []
    for run_split in split:
        out.append(
            {
                "train": torch.from_numpy(np.asarray(run_split["train"])).long(),
                "valid": torch.from_numpy(np.asarray(run_split["valid"])).long(),
                "test": torch.from_numpy(np.asarray(run_split["test"])).long(),
            }
        )
    return out


def accuracy(labels: torch.Tensor, logits: torch.Tensor, idx: torch.Tensor) -> float:
    pred = logits[idx].argmax(dim=-1)
    return float((pred == labels[idx]).float().mean().item())


def save_artifact(
    experiment: str,
    method: str,
    labels: torch.Tensor,
    split_indices: dict[str, torch.Tensor] | list[dict[str, torch.Tensor]],
    logits_by_run: list[np.ndarray],
    metrics: dict[str, float],
    metadata: dict[str, object],
) -> None:
    out_dir = ROOT / "outputs" / experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{method}.npz"
    if isinstance(split_indices, dict):
        split_indices_by_run = [split_indices for _ in logits_by_run]
    else:
        split_indices_by_run = split_indices
    if len(split_indices_by_run) != len(logits_by_run):
        raise ValueError("Need one split dictionary per saved logits run")
    first_split = split_indices_by_run[0]
    arrays = {
        "labels": labels.detach().cpu().numpy().reshape(-1),
        "train_idx": first_split["train"].detach().cpu().numpy(),
        "valid_idx": first_split["valid"].detach().cpu().numpy(),
        "test_idx": first_split["test"].detach().cpu().numpy(),
    }
    for i, (logits, run_split) in enumerate(zip(logits_by_run, split_indices_by_run)):
        arrays[f"logits_run_{i}"] = logits
        arrays[f"train_idx_run_{i}"] = run_split["train"].detach().cpu().numpy()
        arrays[f"valid_idx_run_{i}"] = run_split["valid"].detach().cpu().numpy()
        arrays[f"test_idx_run_{i}"] = run_split["test"].detach().cpu().numpy()
    np.savez(npz_path, **arrays)

    summary = {
        "experiment": experiment,
        "method": method,
        "artifact": str(npz_path.relative_to(ROOT)),
        "metrics_from_training": metrics,
        "metadata": metadata,
    }
    (out_dir / f"{method}.json").write_text(json.dumps(summary, indent=2) + "\n")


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

        splits_cpu = load_released_splits(args.dataset)[: args.runs]

        n = dataset.graph["num_nodes"]
        c = max(dataset.label.max().item() + 1, dataset.label.shape[1])
        d = dataset.graph["node_feat"].shape[1]
        dataset.graph["edge_index"] = to_undirected(dataset.graph["edge_index"])
        dataset.graph["edge_index"], _ = remove_self_loops(dataset.graph["edge_index"])
        dataset.graph["edge_index"], _ = add_self_loops(dataset.graph["edge_index"], num_nodes=n)
        dataset.graph["edge_index"] = dataset.graph["edge_index"].to(device)
        dataset.graph["node_feat"] = dataset.graph["node_feat"].to(device)

        # Official preprocessing: METIS cluster virtual nodes plus label-semantic
        # global virtual nodes. Cached AugEdges files are used when present.
        augment_graph(args, dataset)
        model = parse_model(args, n, c, d, c * args.global_nodes_per_class, device)
        if args.variant == "wo_global":
            for layer in model.layers:
                layer.attn_moe.disable_global = True
        criterion = nn.NLLLoss()
        logits_by_run: list[np.ndarray] = []
        test_scores: list[float] = []

        for run, split_idx_cpu in enumerate(splits_cpu):
            fix_seed(args.seed + run)
            # The official global-mask helper builds label-semantic virtual
            # nodes with CPU labels/features, so keep the released split on CPU
            # for this preprocessing step and move indices to the target device
            # only for training/evaluation.
            modify_globalMask(args, dataset, split_idx_cpu, run)
            split_idx = {k: v.to(device) for k, v in split_idx_cpu.items()}
            dataset.graph["all_feat"] = torch.cat(
                [dataset.graph["node_feat"], dataset.graph["global_feat"]], dim=0
            )
            model.reset_parameters()
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
            best_val = -1.0
            best_logits = None
            best_test = -1.0
            for epoch in range(1, args.epochs + 1):
                model.train()
                optimizer.zero_grad()
                logits = F.log_softmax(model(dataset.graph["all_feat"], dataset.graph["edge_masks"]), dim=-1)
                loss_nodes, loss_global = model.cls_loss(
                    logits, dataset.label, dataset.label_global, split_idx["train"], criterion
                )
                loss = loss_nodes if args.variant == "wo_global" else loss_nodes + loss_global
                loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    eval_logits = F.log_softmax(
                        model(dataset.graph["all_feat"], dataset.graph["edge_masks"]), dim=-1
                    )
                    val = float(eval_acc(dataset.label[split_idx["valid"]], eval_logits[split_idx["valid"]]).item())
                    test = float(eval_acc(dataset.label[split_idx["test"]], eval_logits[split_idx["test"]]).item())
                if val > best_val:
                    best_val = val
                    best_test = test
                    best_logits = eval_logits[:n].detach().cpu().numpy()
                if epoch % args.display_step == 0:
                    print(
                        f"m3dphormer run={run} epoch={epoch} val={val:.4f} "
                        f"test={test:.4f} best_test={best_test:.4f}",
                        flush=True,
                    )
            assert best_logits is not None
            logits_by_run.append(best_logits)
            test_scores.append(best_test)

        params = sum(p.numel() for p in model.parameters())
        save_artifact(
            args.experiment,
            "m3dphormer_wo_global" if args.variant == "wo_global" else "m3dphormer",
            dataset.label[:n].squeeze(1),
            splits_cpu,
            logits_by_run,
            {
                "accuracy_mean": float(np.mean(test_scores)),
                "accuracy_std": float(np.std(test_scores, ddof=1)) if len(test_scores) > 1 else 0.0,
                "params_M": params / 1_000_000,
            },
            {
                "dataset": args.dataset,
                "epochs": args.epochs,
                "runs": args.runs,
                "num_clusters": args.num_clusters,
                "variant": args.variant,
                "implements": "M3Dphormer local/cluster/global masks with bi-level routing and dual attention",
            },
        )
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
    planetoid_name = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}[args.dataset]
    data = Planetoid(root=str(DATA_ROOT / "Planetoid"), name=planetoid_name)[0].to(device)
    labels = data.y
    splits = [{k: v.to(device) for k, v in s.items()} for s in load_released_splits(args.dataset)[: args.runs]]
    logits_by_run: list[np.ndarray] = []
    test_scores: list[float] = []
    last_model = None
    for run, split_idx in enumerate(splits):
        fix_seed(args.seed + run)
        model = GCN(data.x.size(1), args.h_dim, int(labels.max().item() + 1), args.dropout).to(device)
        last_model = model
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        best_val = -1.0
        best_test = -1.0
        best_logits = None
        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            logits = model(data.x, data.edge_index)
            loss = F.cross_entropy(logits[split_idx["train"]], labels[split_idx["train"]])
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                eval_logits = model(data.x, data.edge_index)
                val = accuracy(labels, eval_logits, split_idx["valid"])
                test = accuracy(labels, eval_logits, split_idx["test"])
            if val > best_val:
                best_val = val
                best_test = test
                best_logits = eval_logits.detach().cpu().numpy()
            if epoch % args.display_step == 0:
                print(f"gcn run={run} epoch={epoch} val={val:.4f} test={test:.4f}", flush=True)
        assert best_logits is not None
        logits_by_run.append(best_logits)
        test_scores.append(best_test)

    params = sum(p.numel() for p in last_model.parameters()) if last_model is not None else 0
    save_artifact(
        args.experiment,
        "gcn",
        labels,
        splits,
        logits_by_run,
        {
            "accuracy_mean": float(np.mean(test_scores)),
            "accuracy_std": float(np.std(test_scores, ddof=1)) if len(test_scores) > 1 else 0.0,
            "params_M": params / 1_000_000,
        },
        {"dataset": args.dataset, "epochs": args.epochs, "runs": args.runs},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["m3dphormer", "gcn"], required=True)
    parser.add_argument("--experiment", default="cora_node_classification")
    parser.add_argument("--dataset", default="cora")
    parser.add_argument("--runs", type=int, default=1)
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
    parser.add_argument("--variant", choices=["full", "wo_global"], default="full")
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

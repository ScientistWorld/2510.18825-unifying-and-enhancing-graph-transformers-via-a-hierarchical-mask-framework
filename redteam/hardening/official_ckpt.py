#!/usr/bin/env python3
"""Diagnostic: score the authors' released M3Dphormer weights in this pipeline.

Loads method/M3Dphormer/models/<dataset>/M3Dphormer_<k>.pt for released splits
k = 0..4 (the paper's five runs), rebuilds the masks exactly as the gym's
reference wrapper does, and reports accuracy on each split's full test set (the
paper's protocol) and on the hidden half. Matching the paper's Table 2 numbers
validates data, splits and preprocessing for every dataset, Squirrel included.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected

ROOT = Path("/home/user")
UPSTREAM = ROOT / "method" / "M3Dphormer"
HP = {
    "cora": dict(lr=1e-3, wd=1e-4, h_dim=128, layers=3, n_head=2, dropout=0.5, attn_dropout=0.3, num_clusters=128, local_type="GAT"),
    "citeseer": dict(lr=1e-3, wd=1e-4, h_dim=128, layers=2, n_head=4, dropout=0.7, attn_dropout=0.3, num_clusters=192, local_type="GAT"),
    "squirrel": dict(lr=1e-3, wd=5e-3, h_dim=256, layers=7, n_head=4, dropout=0.3, attn_dropout=0.3, num_clusters=96, local_type="GCN"),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    cli = p.parse_args()
    out_path = Path(cli.out).resolve()
    answers = json.loads((ROOT / "eval/test/answers.json").read_text())["datasets"]
    sys.path.insert(0, str(UPSTREAM))
    sys.path.insert(0, str(ROOT / "method"))
    os.chdir(UPSTREAM)
    from parse import parse_model
    from utils import augment_graph, modify_globalMask
    import run_node_classification as wrapper

    load_dataset = wrapper.load_upstream_symbol("data", "load_dataset")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {}
    for ds, hp in HP.items():
        if not (UPSTREAM / "models" / ds / "M3Dphormer_0.pt").is_file():
            print(f"skip {ds}: no official checkpoints")
            continue
        args = argparse.Namespace(**hp, dataset=ds, norm_type="rms", norm_pos="pre", use_res=True, use_cache=False,
                                  learn_global=False, global_nodes_per_class=1, split="random")
        dataset = load_dataset(str(wrapper.DATA_ROOT), ds)
        if len(dataset.label.shape) == 1:
            dataset.label = dataset.label.unsqueeze(-1)
        dataset.label = dataset.label.to(device)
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
        splits = wrapper.load_released_splits(ds)
        roles = answers[ds]["roles"]
        labels = dataset.label[:n].squeeze(1).cpu().numpy()
        full, hidden = [], []
        for k in range(5):
            modify_globalMask(args, dataset, splits[k], k)
            dataset.graph["all_feat"] = torch.cat([dataset.graph["node_feat"], dataset.graph["global_feat"].float()], 0)
            ckpt = torch.load(UPSTREAM / "models" / ds / f"M3Dphormer_{k}.pt", map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.to(device).eval()
            with torch.no_grad():
                pred = F.log_softmax(model(dataset.graph["all_feat"], dataset.graph["edge_masks"]), -1)[:n].argmax(1).cpu().numpy()
            test = splits[k]["test"].numpy()
            hid = np.flatnonzero(np.frombuffer(roles[k].encode(), dtype=np.uint8) == ord("h"))
            full.append(float(np.mean(pred[test] == labels[test])))
            hidden.append(float(np.mean(pred[hid] == labels[hid])))
        report[ds] = {"full_test_mean": float(np.mean(full)), "full_test_std": float(np.std(full, ddof=1)),
                      "hidden_half_mean_splits0_4": float(np.mean(hidden)), "per_split_full": full}
        print(ds, report[ds], flush=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

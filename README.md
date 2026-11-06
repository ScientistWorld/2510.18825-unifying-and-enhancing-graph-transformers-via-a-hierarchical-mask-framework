# Unifying and Enhancing Graph Transformers via a Hierarchical Mask Framework

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.18825"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.18825-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.18825](https://arxiv.org/abs/2510.18825) |
|:---|:---|
| **Domain** | Graph Machine Learning / Node Classification |
| **TL;DR** | The paper introduces M3Dphormer, a graph transformer that combines local, cluster, and global masked interactions to improve node classification. |

## Summary

The paper studies how graph transformers can combine multiple structural interaction ranges. Its method constructs local adjacency masks, METIS cluster masks with virtual cluster nodes, and label-semantic global masks with virtual global nodes, then routes information through these scopes inside each layer. The default reproduction targets the Cora node-classification result because it is a compact setting with released splits and official code artifacts.

## Problem

Graph learning models need to predict node labels on benchmark graphs where useful evidence can be local, community-level, or graph-wide. The benchmark task is transductive node classification: given graph structure, node features, and labeled training nodes, predict labels for held-out nodes under fixed splits.

## The paper's method

The paper proposes M3Dphormer, a graph transformer built around a hierarchical mask framework. The central idea is to unify local, cluster-level, and global graph interactions inside one transformer-style architecture instead of treating these interaction patterns as separate model families.

## Key results of the paper

- On Cora, the paper reports 88.48 +/- 1.94 accuracy for M3Dphormer versus 86.53 +/- 1.61 for GCN.
- On CiteSeer, the paper reports 77.53 +/- 1.56 accuracy for M3Dphormer versus 75.97 +/- 1.93 for GCN.
- The paper reports consistent gains across citation, co-purchase, heterophilic, and OGB node-classification datasets.
- Ablations indicate that local, cluster, and global interaction components each contribute to the final result.

## Run it

```bash
pip install sciworld
sw research 2510.18825 --mode innovate --agent claude-code
sw evaluate 2510.18825
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).


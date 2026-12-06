# Overview

- **Paper ID:** 2510.18825
- **Title:** Unifying and Enhancing Graph Transformers via a Hierarchical Mask Framework
- **Domain:** Graph Machine Learning / Node Classification
- **TL;DR:** The paper introduces M3Dphormer, a graph transformer that combines local, cluster, and global masked interactions to improve node classification.

## Short Summary

The paper studies how graph transformers can combine multiple structural interaction ranges. Its method constructs local adjacency masks, METIS cluster masks with virtual cluster nodes, and label-semantic global masks with virtual global nodes, then routes information through these scopes inside each layer. The gym reproduces the main node-classification comparison on Cora, CiteSeer and the heterophilous filtered Squirrel graph with the paper's released splits and official code and hyperparameters, scaled up from the paper's 5 runs to 30 runs (10 released splits x 3 seeds) and scored on a hidden half of each split's test nodes.

## Key Results

- On Cora, the paper reports 88.48 +/- 1.94 accuracy for M3Dphormer versus 86.53 +/- 1.61 for GCN.
- On CiteSeer, the paper reports 77.53 +/- 1.56 accuracy for M3Dphormer versus 75.97 +/- 1.93 for GCN.
- On Squirrel, the paper reports 44.34 +/- 1.94 accuracy for M3Dphormer versus 42.19 +/- 2.10 for GCN; removing the global component costs 2.8 points there (41.58).
- The paper reports consistent gains across citation, co-purchase, heterophilic, and OGB node-classification datasets.
- Ablations indicate that local, cluster, and global interaction components each contribute to the final result.

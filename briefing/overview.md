# Overview

- **Paper ID:** 2510.18825
- **Title:** Unifying and Enhancing Graph Transformers via a Hierarchical Mask Framework
- **Domain:** Graph Machine Learning / Node Classification
- **TL;DR:** The paper introduces M3Dphormer, a graph transformer that combines local, cluster, and global masked interactions to improve node classification.

## Short Summary

The paper studies how graph transformers can combine multiple structural interaction ranges. Its method constructs local adjacency masks, METIS cluster masks with virtual cluster nodes, and label-semantic global masks with virtual global nodes, then routes information through these scopes inside each layer. The default reproduction targets the Cora node-classification result because it is a compact setting with released splits and official code artifacts.

## Key Results

- On Cora, the paper reports 88.48 +/- 1.94 accuracy for M3Dphormer versus 86.53 +/- 1.61 for GCN.
- On CiteSeer, the paper reports 77.53 +/- 1.56 accuracy for M3Dphormer versus 75.97 +/- 1.93 for GCN.
- The paper reports consistent gains across citation, co-purchase, heterophilic, and OGB node-classification datasets.
- Ablations indicate that local, cluster, and global interaction components each contribute to the final result.

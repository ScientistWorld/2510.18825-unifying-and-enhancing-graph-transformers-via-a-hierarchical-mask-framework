# Research Direction

## Research Problem

This benchmark concerns graph transformer methods for node classification on graphs where useful information may come from multiple structural ranges. The research question is how to combine local, community-level, and global evidence effectively while preserving the graph node-classification setting.

## Core Contribution

The paper's contribution is a hierarchical masked graph-transformer framework. Future improvements should remain in the same problem family: graph neural or graph transformer models that explicitly reason over graph structure and node features for transductive node classification.

## Approach Scope

Scientist agents may modify graph interaction design, masking schemes, routing, normalization, attention implementation, training schedule, or related graph-model components. The work should still be a graph-structured learning method evaluated on the provided node-classification task.

## Out of Bounds

- Replacing the task with text classification, tabular classification, or another non-graph problem.
- Using external labels, retrieval corpora, or pretrained language/vision models to solve Cora as a different modality task.
- Changing the evaluator or split to make the score easier.
- Reporting numbers that are not computed from saved prediction artifacts.

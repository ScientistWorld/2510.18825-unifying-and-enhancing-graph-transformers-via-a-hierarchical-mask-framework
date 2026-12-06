# Research Direction

## Research Problem

Transductive node classification on graphs whose useful evidence lives at different scales: immediate neighbours, communities, and graph-wide patterns. The benchmark covers two homophilous citation graphs (Cora, CiteSeer), where neighbours usually share a label, and one heterophilous web graph (filtered Squirrel), where they often do not. The question is how to raise held-out accuracy on all three under the same splits, labels and artifact-based evaluation.

## Core Contribution

Improvements should come from how a model uses the provided graph structure, node features and training labels: what each node attends to or aggregates, how evidence from different ranges is combined, and how the model is trained and selected on validation data. The reference is a strong graph model; on Cora a plain GCN is already as accurate, on CiteSeer it is clearly better than GCN, and on Squirrel it is far ahead of GCN yet still far from the accuracy a per-node choice of the best model would reach. Squirrel therefore offers the most room.

## Approach Scope

Scientist agents may change model architecture, interaction / attention design, graph-derived inputs (for example partitions or positional encodings computed from the graph), representation aggregation, normalization, regularization, optimisation schedule and validation-based selection. Each run must still be one model trained on its own split.

## Out of Bounds

- Using labels other than the run's split's training labels (validation labels only for selection), including copying labels from the public dataset files.
- Ensembling independently trained copies of a model, or selecting runs by test accuracy.
- External labelled data, retrieval corpora, or pretrained language / vision models used to solve the graphs as a different-modality task.
- Changing the evaluator, the splits or the node order; reporting numbers not computed from saved prediction artifacts.

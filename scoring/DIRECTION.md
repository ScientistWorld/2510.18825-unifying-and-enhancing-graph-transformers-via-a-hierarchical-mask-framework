# Research Direction

## Research Problem

This benchmark concerns graph-structured node classification on citation networks where useful information may come from both node attributes and graph topology. The research question is how to improve held-out node-label accuracy while preserving the same transductive graph setting, data splits, and artifact-based evaluation.

## Core Contribution

Future improvements should remain in the same problem family: graph learning systems that explicitly use the provided graph structure and node features for transductive node classification. Improvements should be methodological rather than changes to the data, labels, split, or evaluator.

## Approach Scope

Scientist agents may modify model architecture, graph interaction design, representation aggregation, normalization, regularization, optimization schedule, or related graph-model components. The work should still produce prediction artifacts for the provided node-classification tasks.

## Out of Bounds

- Replacing the task with text classification, tabular classification, or another non-graph problem.
- Using external labels, retrieval corpora, or pretrained language/vision models to solve Cora as a different modality task.
- Changing the evaluator or split to make the score easier.
- Reporting numbers that are not computed from saved prediction artifacts.

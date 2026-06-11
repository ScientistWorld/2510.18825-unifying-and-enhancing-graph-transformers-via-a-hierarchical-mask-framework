# Problem Definition

## Research Question

Graph learning models need to predict node labels on benchmark graphs where useful evidence can be local, community-level, or graph-wide. The benchmark task is transductive node classification: given graph structure, node features, and labeled training nodes, predict labels for held-out nodes under fixed splits.

## Why It Matters

Many graph datasets contain signals at different structural scales. A useful model should exploit nearby neighbors without losing broader community and global context, while remaining trainable on standard citation and web graphs.

## Success Criteria

A successful solution improves held-out node classification accuracy over standard graph neural network baselines on the same splits and preprocessing. It should report mean performance and variability across runs, and should keep the evaluation protocol fixed so improvements come from the method rather than changed data splits or preprocessing.

# Problem Definition

## Research Question

Graph learning models need to predict node labels on benchmark graphs where useful evidence can be local, community-level, or graph-wide. The benchmark task is transductive node classification: given graph structure, node features, and the labels of a split's training nodes, predict the labels of that split's held-out nodes.

## Why It Matters

Many graph datasets contain signals at different structural scales. On homophilous graphs (citation networks such as Cora and CiteSeer) neighbours usually share a label, so local evidence is strong; on heterophilous graphs (such as the filtered Squirrel Wikipedia network) neighbours often have different labels and a model has to find evidence further away. A useful model should exploit nearby neighbours without losing broader community and global context, and should work on both kinds of graph.

## Success Criteria

A successful solution improves held-out node classification accuracy on Cora, CiteSeer and Squirrel over the reference on the same released splits and preprocessing, averaged over 30 runs (10 splits x 3 seeds), using only each split's training labels for training. The evaluation protocol is fixed so that improvements come from the method rather than from changed data, splits or labels.

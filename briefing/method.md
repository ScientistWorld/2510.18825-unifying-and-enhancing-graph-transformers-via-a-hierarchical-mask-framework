# Paper's Method

## Key Contribution

The paper proposes M3Dphormer, a graph transformer built around a hierarchical mask framework. The central idea is to unify local, cluster-level, and global graph interactions inside one transformer-style architecture instead of treating these interaction patterns as separate model families.

## Approach

M3Dphormer builds three interaction scopes for each graph. The local scope uses the original graph adjacency. The cluster scope partitions nodes with METIS, adds virtual cluster nodes, and masks attention so nodes interact through their cluster context. The global scope adds label-semantic virtual nodes, with each class represented by multiple global nodes connected to training nodes of that class and to other nodes through the global mask.

Each layer routes information through local, cluster, and global branches with a bi-level gate. The local branch uses a GAT-style local expert (a GCN-style one on Squirrel, per the official configuration), while cluster and global branches use transformer attention under their masks. Training minimises cross-entropy on the split's training nodes plus the label-semantic global nodes, and each run keeps the epoch with the best validation accuracy. The official implementation also includes dual dense/sparse attention paths selected by mask density.

## Main Claims

The primary claim is that hierarchical masked interaction improves node classification accuracy over standard GNNs and previous graph transformer variants. Secondary claims include that the framework can represent several existing graph-transformer designs, that the cluster/global components each contribute through ablations, and that the dual attention implementation improves practical efficiency.

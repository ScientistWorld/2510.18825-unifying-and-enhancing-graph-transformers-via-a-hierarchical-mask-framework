# Experiment Overview

## cora_node_classification

This experiment tests whether a reproduced graph learning system succeeds on the paper's compact citation-network benchmark under the same released data split. It measures overall task success through held-out node-label accuracy and reports run-to-run variability when multiple runs are available.

## cora_global_ablation

This experiment tests whether the full system outperforms a matched ablated version that removes one high-level source of graph context. Its purpose is to check that the reported benefit is tied to the paper's claimed multi-scale modeling effect rather than to unrelated training or data choices.

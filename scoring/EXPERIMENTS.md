# Experiment Overview

## cora_node_classification

This experiment tests whether a reproduced graph learning system succeeds on the paper's compact citation-network benchmark under the same released data split. It measures overall task success through held-out node-label accuracy and reports run-to-run variability when multiple runs are available.

## cora_matched_ablation

This experiment tests whether the full submitted system outperforms a matched ablated version on the same Cora split and training budget. Its purpose is to check that the reported gain is tied to the modeled design difference rather than unrelated data, split, or compute choices.

## citeseer_node_classification

This experiment repeats the main held-out node-label prediction comparison on a second citation graph. It checks whether the observed improvement is not limited to a single dataset while keeping the same artifact format and scoring metric.

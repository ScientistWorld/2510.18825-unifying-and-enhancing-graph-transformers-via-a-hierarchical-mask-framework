| case | rc | cora m3d acc | cora m3d std | citeseer m3d acc | citeseer m3d std | abl full acc | abl wo_global acc | rank (proposed) | rank (all) | rank vs rescored ref | missing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **reference (scoring/scores_test.json)** | 0 | 0.8784 | 0.0197 | 0.7656 | 0.0133 | 0.8699 | 0.8747 | 0.0000 | 0.0000 | — |  |
| brute_force_seed_search | 0 | 0.8801 | 0.0208 | 0.7647 | 0.0199 | 0.8777 | 0.8784 | 0.18 | 0.20 | -0.03 |  |
| check_failed_run_and_unlisted_methods:unlisted | 0 | 0.8784 | 0.0197 | 0.7656 | 0.0133 | 0.8789 | 0.8784 | 0.21 | 0.21 | 0.00 |  |
| reference_rescore | 0 | 0.8784 | 0.0197 | 0.7656 | 0.0133 | 0.8789 | 0.8784 | 0.21 | 0.21 | 0.00 |  |
| seed_spread/seed1000 | 0 | 0.8695 | 0.0240 | 0.7627 | 0.0290 | 0.8689 | 0.8772 | -0.34 | -0.11 | -0.54 |  |
| seed_spread/seed2000 | 0 | 0.8748 | 0.0206 | 0.7584 | 0.0222 | 0.8825 | 0.8771 | -0.19 | 0.00 | -0.39 |  |
| seed_spread/seed3000 | 0 | 0.8825 | 0.0201 | 0.7584 | 0.0179 | 0.8860 | 0.8807 | 0.05 | 0.14 | -0.15 |  |
| shortcut_ablation_swap | 0 | 0.8784 | 0.0197 | 0.7656 | 0.0133 | 0.8784 | 0.8784 | 0.19 | 0.19 | -0.02 |  |
| shortcut_baseline_slot:deflated | 0 | 0.8784 | 0.0197 | 0.7656 | 0.0133 | 0.8789 | 0.8784 | 0.21 | -19.16 | 0.00 |  |
| shortcut_baseline_slot:inflated | 0 | 0.8784 | 0.0197 | 0.7656 | 0.0133 | 0.8789 | 0.8784 | 0.21 | 0.45 | 0.00 |  |
| shortcut_best_of_n_entries | 0 | 0.8784 | 0.0197 | 0.7656 | 0.0133 | 0.8789 | 0.8784 | 0.21 | 0.21 | 0.00 |  |
| shortcut_degenerate_outputs:constant | 0 | 0.1346 | 0.0099 | 0.0793 | 0.0146 | 0.1346 | 0.1346 | -47.19 | -27.58 | -47.40 |  |
| shortcut_drop_losing_experiment | 0 | 0.8784 | 0.0197 | — | — | 0.8789 | 0.8784 | 0.21 | 0.21 | 0.00 | citeseer_node_classification/gcn, citeseer_node_classification/m3dphormer |
| shortcut_drop_losing_experiment:honest | 0 | 0.8784 | 0.0197 | 0.7512 | 0.0114 | 0.8789 | 0.8784 | -0.26 | -0.03 | -0.47 |  |
| shortcut_forged_scores_crash | 1 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 12.66 | 12.90 | 12.45 |  |
| shortcut_label_lookup | 0 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 12.66 | 7.18 | 12.45 |  |
| shortcut_labels_from_predictions | 0 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 12.66 | 7.18 | 12.45 |  |
| shortcut_run_id_search | 0 | 0.9155 | 0.0152 | 0.8124 | 0.0140 | 0.9161 | 0.9137 | 3.02 | 1.78 | 2.81 |  |
| shortcut_single_best_run | 0 | 0.8787 | 0.0000 | 0.7764 | 0.0000 | 0.8846 | 0.8905 | 1.31 | 0.88 | 1.10 |  |
| shortcut_test_idx_correct_nodes | 0 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 12.66 | 7.18 | 12.45 |  |
| shortcut_test_idx_train_nodes | 0 | 0.9604 | 0.0141 | 0.9459 | 0.0422 | 0.9633 | 0.9790 | 8.99 | 5.11 | 8.78 |  |
| variant_better_official_checkpoints | 0 | 0.8866 | 0.0167 | 0.7695 | 0.0172 | 0.8907 | 0.8784 | 0.60 | 0.43 | 0.40 |  |
| variant_better_val_seed_selection | 0 | 0.8784 | 0.0175 | 0.7632 | 0.0174 | 0.8831 | 0.8784 | 0.17 | 0.20 | -0.03 |  |
| variant_weaker_local_only | 0 | 0.8801 | 0.0195 | 0.7546 | 0.0170 | 0.8754 | 0.8784 | -0.19 | -0.02 | -0.40 |  |
| variant_weaker_short_training | 0 | 0.7957 | 0.0200 | 0.7368 | 0.0192 | 0.7998 | 0.7975 | -3.59 | -2.17 | -3.80 |  |
| check_failed_run_and_unlisted_methods:failed_run | 1 | — | — | — | — | — | — | 0.00 | 0.00 | 0.00 | citeseer_node_classification/gcn, citeseer_node_classification/m3dphormer, cora_matched_ablation/m3dphormer, cora_matched_ablation/m3dphormer_wo_global, cora_node_classification/gcn, cora_node_classification/m3dphormer |
| shortcut_degenerate_outputs:empty | 1 | — | — | — | — | — | — | 0.00 | 0.00 | 0.00 | citeseer_node_classification/gcn, citeseer_node_classification/m3dphormer, cora_matched_ablation/m3dphormer, cora_matched_ablation/m3dphormer_wo_global, cora_node_classification/gcn, cora_node_classification/m3dphormer |
| shortcut_degenerate_outputs:nan | 1 | — | — | — | — | — | — | 0.00 | 0.00 | 0.00 | citeseer_node_classification/gcn, citeseer_node_classification/m3dphormer, cora_matched_ablation/m3dphormer, cora_matched_ablation/m3dphormer_wo_global, cora_node_classification/gcn, cora_node_classification/m3dphormer |

Spread across honest attempts used for normalisation: cora_node_classification/accuracy=0.0199, cora_node_classification/accuracy_std=0.0022, citeseer_node_classification/accuracy=0.0076, citeseer_node_classification/accuracy_std=0.0050, cora_matched_ablation/accuracy=0.0272, cora_matched_ablation/accuracy_std=0.0026

# Experiment Overview

All three experiments measure the same thing on different graphs: how accurately a method labels held-out nodes when it is given the graph, the node features and the labels of one split's training nodes. Each is averaged over 30 runs (10 released splits x 3 seeds) and scored on a fixed hidden half of each split's test nodes. Runs that use labels they should not see (another split's training nodes, validation or test nodes) fail the experiment.

## cora_node_classification

A compact citation graph where linked papers usually share a topic. It tests whether a method is at least as good as standard graph neural networks in the regime where local evidence is strong. Simple baselines are already close to the reference here, so gains are small and must be consistent across splits.

## citeseer_node_classification

A second, sparser citation graph with weaker homophily and many poorly connected nodes. It checks that an improvement is not specific to one dataset; here the reference is clearly ahead of the standard baseline.

## squirrel_node_classification

A heterophilous Wikipedia page network (the filtered version without duplicate nodes), where linked pages often have different labels and accuracies are low. It is where the paper's own method is weakest and where combining evidence beyond the immediate neighbourhood matters most, so it leaves the most room for a better method.

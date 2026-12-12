from llm_graph_cf import metrics

NODE_TRUTH = {
    "Target_Node_ID": 40,
    "Factual_Target_Node_Neighbors": "14, 38",
    "Factual_Target_Node_Features": "control, autom, path",
    "Counterfactual_Target_Node_Neighbors": "38",
    "Counterfactual_Target_Node_Features": "control, autom, path",
    "Factual_Target_Node_Class": "Probabilistic_Methods",
    "Counterfactual_Target_Node_class": "Reinforcement_Learning",
}

PERFECT_NODE_ANSWER = {
    "Target_Node_ID": "40",
    "Factual_Target_Node_Neighbors": ["38", "14"],
    "Factual_Target_Node_Features": ["path", "control", "autom"],
    "Counterfactual_Target_Node_Neighbors": ["38"],
    "Counterfactual_Target_Node_Features": "control, autom, path",
    "Counterfactual_Target_Node_class": "Reinforcement_Learning",
}


def test_node_metrics_on_a_perfect_answer():
    assert all(metric(PERFECT_NODE_ANSWER, NODE_TRUTH) for metric in metrics.NODE_METRICS.values())


def test_node_metrics_in_paper_order():
    assert list(metrics.NODE_METRICS) == ["TNI", "CCI", "FTNF", "CFTNF", "CFTNN", "FTNN"]
    assert list(metrics.GRAPH_METRICS) == ["FTC", "CTC", "NDIFF", "EDIFF"]


def test_wrong_target_node():
    assert not metrics.target_node_identification({"Target_Node_ID": 41}, NODE_TRUTH)


def test_lists_must_have_the_same_items():
    answer = dict(PERFECT_NODE_ANSWER, Counterfactual_Target_Node_Neighbors=["38", "14"])
    assert not metrics.counterfactual_target_node_neighbors(answer, NODE_TRUTH)
    # Node ids are compared as written: integers do not match the ids of the ground truth.
    answer = dict(PERFECT_NODE_ANSWER, Counterfactual_Target_Node_Neighbors=[38])
    assert not metrics.counterfactual_target_node_neighbors(answer, NODE_TRUTH)


def test_missing_or_malformed_fields_are_mismatches():
    assert not any(metric({}, NODE_TRUTH) for metric in metrics.NODE_METRICS.values())
    answer = dict(PERFECT_NODE_ANSWER, Factual_Target_Node_Features=[["control"]])  # unhashable items
    assert not metrics.factual_target_node_features(answer, NODE_TRUTH)


GRAPH_TRUTH = {
    "Factual_Target_Graph_Class": "a",
    "CounterFactual_Target_Graph_Class": "i",
    "Node_Differences": [0, 3],
    "Edge_differences": [[25, 24], [28, 29]],
}


def test_graph_metrics():
    answer = {
        "Factual_Target_Graph_Class": "a",
        "CounterFactual_Target_Graph_Class": "i",
        "Node_Differences": [0, 3],
        "Edge_Differences": [[25, 24], [28, 29]],
    }
    assert all(metric(answer, GRAPH_TRUTH) for metric in metrics.GRAPH_METRICS.values())


def test_graph_differences_are_compared_as_lists():
    # Same nodes in another order, and edges written as tuples: both are mismatches.
    answer = {"Node_Differences": [3, 0], "Edge_Differences": [(25, 24), (28, 29)]}
    assert not metrics.node_differences(answer, GRAPH_TRUTH)
    assert not metrics.edge_differences(answer, GRAPH_TRUTH)

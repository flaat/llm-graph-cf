"""Per-instance metrics.

Each metric compares the dictionary filled by the LLM (``predicted``) with the
ground truth of one instance (``truth``) and returns ``True`` on a match. A
missing or malformed field counts as a mismatch. Scores are the fraction of
instances that match, see :mod:`llm_graph_cf.evaluation`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from functools import wraps
from typing import Any

Record = Mapping[str, Any]
Metric = Callable[[Record, Record], bool]


def _mismatch_on_error(metric: Callable[[Record, Record], Any]) -> Metric:
    @wraps(metric)
    def wrapper(predicted: Record, truth: Record) -> bool:
        try:
            return bool(metric(predicted, truth))
        except (KeyError, TypeError):
            return False

    return wrapper


def _as_list(value: Any) -> Any:
    """Split a comma-separated string into items; leave any other value unchanged."""
    return value.replace(" ", "").split(",") if type(value) is str else value


def _same_items(a: Any, b: Any) -> bool:
    """Equal as multisets: the order of the items does not matter."""
    return Counter(_as_list(a)) == Counter(_as_list(b))


# --- Node classification (Cora, CiteSeer) -------------------------------------------------


@_mismatch_on_error
def target_node_identification(predicted: Record, truth: Record) -> bool:
    """TNI: the LLM reports the target node."""
    return str(predicted["Target_Node_ID"]) == str(truth["Target_Node_ID"])


@_mismatch_on_error
def counterfactual_class_identification(predicted: Record, truth: Record) -> bool:
    """CCI: the LLM reports the class predicted by the oracle for the target node of the counterfactual."""
    return predicted["Counterfactual_Target_Node_class"] == truth["Counterfactual_Target_Node_class"]


@_mismatch_on_error
def factual_target_node_features(predicted: Record, truth: Record) -> bool:
    """FTNF: the LLM reports the features of the target node in the factual graph."""
    return _same_items(predicted["Factual_Target_Node_Features"], truth["Factual_Target_Node_Features"])


@_mismatch_on_error
def counterfactual_target_node_features(predicted: Record, truth: Record) -> bool:
    """CFTNF: the LLM reports the features of the target node in the counterfactual graph."""
    return _same_items(
        predicted["Counterfactual_Target_Node_Features"], truth["Counterfactual_Target_Node_Features"]
    )


@_mismatch_on_error
def counterfactual_target_node_neighbors(predicted: Record, truth: Record) -> bool:
    """CFTNN: the LLM reports the neighbours of the target node in the counterfactual graph."""
    return _same_items(
        predicted["Counterfactual_Target_Node_Neighbors"], truth["Counterfactual_Target_Node_Neighbors"]
    )


@_mismatch_on_error
def factual_target_node_neighbors(predicted: Record, truth: Record) -> bool:
    """FTNN: the LLM reports the neighbours of the target node in the factual graph."""
    return _same_items(predicted["Factual_Target_Node_Neighbors"], truth["Factual_Target_Node_Neighbors"])


# --- Graph classification (AIDS) -----------------------------------------------------------


@_mismatch_on_error
def factual_graph_class(predicted: Record, truth: Record) -> bool:
    """FTC: the LLM reports the class of the factual graph."""
    return predicted["Factual_Target_Graph_Class"] == truth["Factual_Target_Graph_Class"]


@_mismatch_on_error
def counterfactual_graph_class(predicted: Record, truth: Record) -> bool:
    """CTC: the LLM reports the class of the counterfactual graph."""
    return predicted["CounterFactual_Target_Graph_Class"] == truth["CounterFactual_Target_Graph_Class"]


@_mismatch_on_error
def node_differences(predicted: Record, truth: Record) -> bool:
    """NDIFF: the LLM reports the list of nodes whose features changed (same list, same order)."""
    return predicted["Node_Differences"] == truth["Node_Differences"]


@_mismatch_on_error
def edge_differences(predicted: Record, truth: Record) -> bool:
    """EDIFF: the LLM reports the list of changed edges (same list, same order)."""
    return predicted["Edge_Differences"] == truth["Edge_differences"]


# Metrics in the order used in the paper. FTNN is computed but not reported in the paper.
NODE_METRICS: dict[str, Metric] = {
    "TNI": target_node_identification,
    "CCI": counterfactual_class_identification,
    "FTNF": factual_target_node_features,
    "CFTNF": counterfactual_target_node_features,
    "CFTNN": counterfactual_target_node_neighbors,
    "FTNN": factual_target_node_neighbors,
}

GRAPH_METRICS: dict[str, Metric] = {
    "FTC": factual_graph_class,
    "CTC": counterfactual_graph_class,
    "NDIFF": node_differences,
    "EDIFF": edge_differences,
}

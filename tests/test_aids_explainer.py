"""Descriptions and ground truth of the AIDS explainer (no torch needed)."""

import json
import re

import pytest

from llm_graph_cf.explainers.aids_gnnexplainer import ATOM_SYMBOLS, GRAPH_CLASSES, describe_graph, ground_truth

N_LABELS = 38


def one_hot(index):
    return [1.0 if i == index else 0.0 for i in range(N_LABELS)]


def test_describe_graph():
    features = [
        [1.0, 0.0, 1.23456, -2.0, *one_hot(0)],
        [2.0, 0.0, 0.0, 0.0, *one_hot(1)],
        [1.0, 1.0, 0.5, 0.5, *one_hot(2)],
    ]
    assert describe_graph(features, [[0, 1], [1, 0]], 1) == (
        "This graph is classified as class i. The graph contains the following nodes: "
        "The node 0 has as attributes chem = 1.0, charge = 0.0, x = 1.2346, y = -2.0000  and is labeled as C. "
        "It is connected with the nodes 1. "
        "The node 1 has as attributes chem = 2.0, charge = 0.0, x = 0.0000, y = 0.0000  and is labeled as O. "
        "It is connected with the nodes 0. "
        "The node 2 has as attributes chem = 1.0, charge = 1.0, x = 0.5000, y = 0.5000  and is labeled as N. "
        "It is connected with the nodes no connections."
    )


def test_ground_truth():
    factual = ([[1.0], [2.0], [3.0]], [[0, 1, 1, 2], [1, 0, 2, 1]], 0)
    counterfactual = ([[1.0], [2.5], [3.0]], [[0, 1, 2], [1, 0, 1]], 1)
    truth = ground_truth(*factual, *counterfactual)
    assert truth["Factual_Target_Graph_Class"] == "a"
    assert truth["CounterFactual_Target_Graph_Class"] == "i"
    assert truth["Node_Differences"] == [1]
    assert truth["Edge_differences"] == [(1, 2)]
    with pytest.raises(ValueError, match="same nodes"):
        ground_truth([[1.0]], [[], []], 0, [], [[], []], 1)


NODE = re.compile(
    r"The node (\d+) has as attributes chem = (\S+), charge = (\S+), x = (\S+), y = (\S+)  "
    r"and is labeled as (\w+)\. It is connected with the nodes ([^.]*)\."
)
SYMBOL_INDEX = {symbol: index for index, symbol in ATOM_SYMBOLS.items()}
CLASS_INDEX = {label: index for index, label in GRAPH_CLASSES.items()}


def parse_description(text):
    """Features, neighbours and class of a stored description (x and y are rounded to 4 decimals)."""
    graph_class = CLASS_INDEX[re.match(r"This graph is classified as class (\w)\.", text).group(1)]
    features, neighbours = [], []
    for node, (index, chem, charge, x, y, symbol, connected) in enumerate(NODE.findall(text)):
        assert int(index) == node
        features.append([float(chem), float(charge), float(x), float(y), *one_hot(SYMBOL_INDEX[symbol])])
        neighbours.append([] if connected == "no connections" else [int(n) for n in connected.split(", ")])
    return features, neighbours, graph_class


def test_the_stored_explainer_outputs_are_reproduced(data_dir):
    """Rebuild the 97 stored AIDS instances from their descriptions and describe them again.

    The factual edges are taken in the order of TUDataset (sorted by source, then target);
    the counterfactual ones are the factual edges minus the removed ones of the ground truth.
    """
    folder = data_dir / "aids" / "gnnexplainer"
    factual = json.loads((folder / "random_seed_42_factual_graph_descriptions.json").read_text(encoding="utf-8"))
    counterfactual = json.loads(
        (folder / "random_seed_42_counterfactual_graph_descriptions.json").read_text(encoding="utf-8")
    )
    truths = json.loads((folder / "random_seed_42_factual_dict.json").read_text(encoding="utf-8"))
    assert len(truths) == 97
    for key, truth in truths.items():
        f_features, f_neighbours, f_class = parse_description(factual[key])
        cf_features, _, cf_class = parse_description(counterfactual[key])
        f_edges = sorted((u, v) for u, vs in enumerate(f_neighbours) for v in vs)
        removed = {tuple(edge) for edge in truth["Edge_differences"]}
        cf_edges = [edge for edge in f_edges if edge not in removed]
        f_index = [[u for u, _ in f_edges], [v for _, v in f_edges]]
        cf_index = [[u for u, _ in cf_edges], [v for _, v in cf_edges]]

        assert describe_graph(f_features, f_index, f_class) == factual[key], key
        assert describe_graph(cf_features, cf_index, cf_class) == counterfactual[key], key
        rebuilt = json.loads(json.dumps(ground_truth(f_features, f_index, f_class, cf_features, cf_index, cf_class)))
        assert rebuilt == truth, key

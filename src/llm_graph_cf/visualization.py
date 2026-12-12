"""Drawings of the neighbourhood of a target node (needs matplotlib and networkx)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_NODE_CLASS = re.compile(r"The node (\d+) .*? it is classified as ([\w_]+)")
_COUNTERFACTUAL_START = re.compile(r"given the counterfactual example:", re.IGNORECASE)


def node_classes_from_prompt(prompt: str) -> tuple[dict[int, str], dict[int, str]]:
    """Class of every node in the factual and in the counterfactual graph of a prompt."""
    parts = _COUNTERFACTUAL_START.split(prompt, maxsplit=1)
    factual, counterfactual = (parts[0], parts[1]) if len(parts) == 2 else (prompt, "")
    return _classes(factual), _classes(counterfactual)


def _classes(text: str) -> dict[int, str]:
    return {int(node): label for node, label in _NODE_CLASS.findall(text)}


def _neighbours(value: Any) -> list[str]:
    if isinstance(value, str):
        return [n for n in value.replace(" ", "").split(",") if n]
    return [str(n) for n in value or []]


def draw_target_neighbourhood(
    record: Mapping[str, Any],
    factual_classes: Mapping[int, str],
    counterfactual_classes: Mapping[int, str],
    path: Path,
) -> None:
    """Draw the target node and its neighbours in the factual and counterfactual graphs, side by side."""
    import networkx as nx
    from matplotlib.figure import Figure

    target = str(record["Target_Node_ID"])
    sides = {
        "Factual": (record["Factual_Target_Node_Class"], record["Factual_Target_Node_Neighbors"], factual_classes),
        "Counterfactual": (
            record["Counterfactual_Target_Node_class"],
            record["Counterfactual_Target_Node_Neighbors"],
            counterfactual_classes,
        ),
    }
    graphs = {}
    for side, (target_class, neighbours, classes) in sides.items():
        graph = nx.DiGraph()
        graph.add_node(target, label=target_class)
        for neighbour in _neighbours(neighbours):
            graph.add_node(neighbour, label=classes.get(int(neighbour), "Unknown"))
            graph.add_edge(target, neighbour)
        graphs[side] = graph

    # One layout for both drawings, so that the two neighbourhoods are easy to compare.
    positions = nx.spring_layout(nx.compose(*graphs.values()), k=0.5, scale=1.5, seed=0)
    figure = Figure(figsize=(20, 10))
    for ax, (side, graph) in zip(figure.subplots(1, 2), graphs.items()):
        style = dict(node_size=2000, node_color="skyblue", font_weight="bold", arrowsize=20, ax=ax)
        class_labels = {node: f"\n\n{graph.nodes[node]['label']}" for node in graph.nodes}
        nx.draw(graph, positions, with_labels=True, labels=class_labels, font_size=12, **style)
        nx.draw(graph, positions, with_labels=True, font_size=14, **style)
        ax.set_xlim([1.3 * x for x in ax.get_xlim()])
        ax.set_ylim([1.3 * y for y in ax.get_ylim()])
        ax.set_title(f"{side} Graph Representation", fontsize=24)
    figure.savefig(path, bbox_inches="tight")

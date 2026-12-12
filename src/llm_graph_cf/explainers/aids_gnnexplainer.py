"""Counterfactuals of AIDS molecules with GNNExplainer (graph classification).

1. A GCN oracle is trained on AIDS (TUDataset, 80/20 split).
2. GNNExplainer (torch_geometric) scores the edges and the node attributes of
   each test graph. The counterfactual removes the ``removed_edges`` directed
   edges with the highest score (the reverse direction of an edge is kept) and,
   in every node, randomly perturbs the attribute with the highest score among
   chem, charge, x and y.
3. A test graph is kept when the oracle prediction changes. The description of
   the graph, the description of its counterfactual and the ground truth of the
   differences are written to ``<data_dir>/aids/gnnexplainer/``.

Needs the ``explainer`` extra (torch and torch_geometric).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_graph_cf import paths

logger = logging.getLogger(__name__)

# Index of the one-hot atom label -> chemical symbol.
ATOM_SYMBOLS = {
    0: "C", 1: "O", 2: "N", 3: "Cl", 4: "F", 5: "S", 6: "Se", 7: "P", 8: "Na", 9: "I",
    10: "Co", 11: "Br", 12: "Li", 13: "Si", 14: "Mg", 15: "Cu", 16: "As", 17: "B", 18: "Pt",
    19: "Ru", 20: "K", 21: "Pd", 22: "Au", 23: "Te", 24: "W", 25: "Rh", 26: "Zn", 27: "Bi",
    28: "Pb", 29: "Ge", 30: "Sb", 31: "Sn", 32: "Ga", 33: "Hg", 34: "Ho", 35: "Tl", 36: "Ni", 37: "Tb",
}  # fmt: skip
GRAPH_CLASSES = {0: "a", 1: "i"}  # active / inactive against HIV
N_ATTRIBUTES = 4  # chem, charge, x, y; the other node features are the one-hot atom label

Features = Sequence[Sequence[float]]  # one row per node
EdgeIndex = Sequence[Sequence[int]]  # source and target lists of the directed edges


@dataclass(frozen=True)
class ExplainerConfig:
    seed: int = paths.DEFAULT_SEED
    epochs: int = 99  # as in the original training loop, range(1, 100)
    lr: float = 0.01
    batch_size: int = 32
    explainer_epochs: int = 1000
    removed_edges: int = 5
    perturbed_attributes: int = 1


# --- Descriptions and ground truth: plain Python, no torch -------------------------------------


def describe_graph(features: Features, edge_index: EdgeIndex, graph_class: int) -> str:
    """Incident description of a molecule, as given to the LLM."""
    sources, targets = edge_index
    descriptions = []
    for node, row in enumerate(features):
        chem, charge, x, y = row[:N_ATTRIBUTES]
        labels = list(row[N_ATTRIBUTES:])
        symbol = ATOM_SYMBOLS.get(labels.index(max(labels)), "unknown") if labels else "unknown"
        # The order of the set is the one of the stored descriptions: keep the construction as it is.
        neighbours = list(
            set([t for s, t in zip(sources, targets) if s == node] + [s for s, t in zip(sources, targets) if t == node])
        )
        connected = ", ".join(str(n) for n in neighbours) if neighbours else "no connections"
        descriptions.append(
            f"The node {node} has as attributes chem = {chem}, charge = {charge}, x = {x:.4f}, y = {y:.4f}  "
            f"and is labeled as {symbol}. It is connected with the nodes {connected}."
        )
    return (
        f"This graph is classified as class {GRAPH_CLASSES.get(graph_class, 'unknown')}. "
        f"The graph contains the following nodes: {' '.join(descriptions)}"
    )


def ground_truth(
    factual_features: Features,
    factual_edge_index: EdgeIndex,
    factual_class: int,
    counterfactual_features: Features,
    counterfactual_edge_index: EdgeIndex,
    counterfactual_class: int,
) -> dict[str, Any]:
    """What changes from the factual to the counterfactual graph, as the LLM should report it."""
    if len(factual_features) != len(counterfactual_features):
        raise ValueError("The factual and counterfactual graphs must have the same nodes.")
    changed_nodes = [
        node for node, (before, after) in enumerate(zip(factual_features, counterfactual_features)) if before != after
    ]
    factual_edges = set(zip(*factual_edge_index))
    counterfactual_edges = set(zip(*counterfactual_edge_index))
    # Removed and added edges, in the order of the stored ground truth.
    changed_edges = list((factual_edges - counterfactual_edges).union(counterfactual_edges - factual_edges))
    return {
        "Factual_Target_Graph_Class": GRAPH_CLASSES[factual_class],
        "CounterFactual_Target_Graph_Class": GRAPH_CLASSES[counterfactual_class],
        "Node_Differences": changed_nodes,
        "Edge_differences": changed_edges,
        "Natural_Language_Explanation": None,
    }


# --- Oracle and explainer: torch and torch_geometric -------------------------------------------


def _make_oracle(num_features: int, num_classes: int) -> Any:
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv, global_mean_pool

    class GCN(torch.nn.Module):
        """Two GCN layers, mean pooling and two linear layers."""

        def __init__(self) -> None:
            super().__init__()
            self.conv1 = GCNConv(num_features, 64)
            self.conv2 = GCNConv(64, 64)
            self.fc1 = torch.nn.Linear(64, 32)
            self.fc2 = torch.nn.Linear(32, num_classes)

        def forward(self, x: Any, edge_index: Any, batch: Any) -> Any:
            x = F.relu(self.conv1(x, edge_index))
            x = F.relu(self.conv2(x, edge_index))
            x = global_mean_pool(x, batch)
            x = F.relu(self.fc1(x))
            return F.log_softmax(self.fc2(x), dim=1)

    return GCN()


def run(config: ExplainerConfig, *, data_dir: Path, dataset_root: Path) -> dict[str, Path]:
    """Train the oracle, generate the counterfactuals and write the explainer outputs."""
    import torch
    from torch_geometric.datasets import TUDataset
    from torch_geometric.explain import Explainer, GNNExplainer
    from torch_geometric.loader import DataLoader
    from tqdm import tqdm

    dataset = TUDataset(root=str(dataset_root), name="AIDS", use_node_attr=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    dataset = dataset.shuffle()
    split = len(dataset) // 10 * 8
    train_dataset, test_dataset = dataset[:split], dataset[split:]
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    model = _make_oracle(dataset.num_features, dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = torch.nn.CrossEntropyLoss()
    for _ in range(config.epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch.x, batch.edge_index, batch.batch), batch.y)
            loss.backward()
            optimizer.step()

    model.eval()
    correct = 0
    for batch in test_loader:
        batch = batch.to(device)
        correct += (model(batch.x, batch.edge_index, batch.batch).argmax(dim=1) == batch.y).sum().item()
    logger.info("Oracle accuracy on the test set: %.4f", correct / len(test_dataset))

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=config.explainer_epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="graph", return_type="log_probs"),
    )
    factual_descriptions: dict[int, str] = {}
    counterfactual_descriptions: dict[int, str] = {}
    truths: dict[int, dict[str, Any]] = {}
    for data in tqdm(test_dataset, desc="Counterfactuals"):
        data = data.to(device)
        factual_class = model(data.x, data.edge_index, data.batch).argmax(dim=1).item()
        explanation = explainer(data.x, data.edge_index, batch=data.batch)

        edge_index = data.edge_index.clone()
        for edge in explanation.edge_mask.argsort(descending=True)[: config.removed_edges]:
            edge_index[:, edge] = -1
        edge_index = edge_index[:, edge_index[0] != -1]

        features = data.x.clone()
        for node in range(features.shape[0]):
            ranking = explanation.node_mask[node, :N_ATTRIBUTES].argsort(descending=True)
            for attribute in ranking[: config.perturbed_attributes]:
                features[node, attribute] = torch.rand(1).item() * (1 - features[node, attribute])

        counterfactual_class = model(features, edge_index, data.batch).argmax(dim=1).item()
        if counterfactual_class == factual_class:
            continue
        # The factual class is the oracle prediction, as for the counterfactual. The original
        # script used the dataset label here, so 12 of the 97 stored AIDS instances have the
        # same class on both sides.
        factual = (data.x.tolist(), data.edge_index.tolist(), factual_class)
        counterfactual = (features.tolist(), edge_index.tolist(), counterfactual_class)
        key = len(truths)
        factual_descriptions[key] = describe_graph(*factual)
        counterfactual_descriptions[key] = describe_graph(*counterfactual)
        truths[key] = ground_truth(*factual, *counterfactual)
    logger.info("Counterfactuals found for %d of %d test graphs", len(truths), len(test_dataset))

    outputs = {
        "factual": paths.graph_descriptions_path(data_dir, "aids", "gnnexplainer", config.seed, "factual"),
        "counterfactual": paths.graph_descriptions_path(data_dir, "aids", "gnnexplainer", config.seed, "counterfactual"),
        "ground_truth": paths.graph_ground_truth_path(data_dir, "aids", "gnnexplainer", config.seed),
    }
    outputs["factual"].parent.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("factual", factual_descriptions),
        ("counterfactual", counterfactual_descriptions),
        ("ground_truth", truths),
    ):
        with open(outputs[name], "w", encoding="utf-8") as file:
            json.dump(content, file, indent=4)
    return outputs

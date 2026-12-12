"""Datasets, explainers and LLMs used in the paper: the single source of truth.

Every other module (and the command-line interface) refers to the keys defined
here, so names and Hugging Face checkpoints are never repeated elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Task = Literal["node", "graph"]


@dataclass(frozen=True)
class Dataset:
    key: str
    label: str
    task: Task
    explainers: tuple[str, ...]


@dataclass(frozen=True)
class Explainer:
    key: str
    label: str


@dataclass(frozen=True)
class Model:
    """An LLM, identified by its Hugging Face checkpoint."""

    key: str
    hf_id: str
    family: str | None = None
    size_b: float | None = None

    @property
    def name(self) -> str:
        """Checkpoint name without the organisation, used in result file names."""
        return self.hf_id.split("/")[-1]


EXPLAINERS: dict[str, Explainer] = {
    e.key: e
    for e in (
        Explainer("cf-gnn", "CF-GNNExplainer"),
        Explainer("cf-gnnfeatures", "CF-GNNFeatures"),
        Explainer("gnnexplainer", "GNNExplainer"),
    )
}

DATASETS: dict[str, Dataset] = {
    d.key: d
    for d in (
        Dataset("cora", "Cora", "node", ("cf-gnn", "cf-gnnfeatures")),
        Dataset("citeseer", "CiteSeer", "node", ("cf-gnn", "cf-gnnfeatures")),
        Dataset("aids", "AIDS", "graph", ("gnnexplainer",)),
    )
}

MODELS: dict[str, Model] = {
    m.key: m
    for m in (
        Model("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4", "Qwen2.5", 0.5),
        Model("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4", "Qwen2.5", 1.5),
        Model("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4", "Qwen2.5", 3),
        Model("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", "Qwen2.5", 7),
        Model("qwen2.5-14b", "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4", "Qwen2.5", 14),
        Model("llama-3.1-8b", "meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1", 8),
        Model("llama-3.2-3b", "meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2", 3),
        Model("mistral-7b-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", "Mistral-v0.3", 7),
        Model("phi-3.5-mini", "microsoft/Phi-3.5-mini-instruct", "Phi-3.5", 3.8),
        # Responses are stored in data/results, but the model is not part of the paper.
        Model("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2", 1.7),
    )
}


def get_dataset(key: str) -> Dataset:
    return _lookup(DATASETS, key, "dataset")


def get_explainer(key: str) -> Explainer:
    return _lookup(EXPLAINERS, key, "explainer")


def resolve_model(name: str) -> Model:
    """Return the registered model ``name``, or wrap a Hugging Face id (``org/model``)."""
    if name in MODELS:
        return MODELS[name]
    if "/" in name:
        return Model(key=name, hf_id=name)
    raise ValueError(
        f"Unknown model {name!r}: use one of {', '.join(MODELS)} "
        "or a Hugging Face id such as 'Qwen/Qwen2.5-7B-Instruct'."
    )


def check_combination(dataset: Dataset, explainer: Explainer) -> None:
    if explainer.key not in dataset.explainers:
        raise ValueError(
            f"The {explainer.label} counterfactuals are not available for {dataset.label}: "
            f"use {' or '.join(dataset.explainers)}."
        )


def _lookup(table: dict, key: str, kind: str):
    try:
        return table[key]
    except KeyError:
        raise ValueError(f"Unknown {kind} {key!r}: use one of {', '.join(table)}.") from None

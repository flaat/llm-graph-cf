"""File-name conventions for the explainer outputs and the LLM responses.

Explainer outputs live in ``<data_dir>/<dataset>/<explainer>/`` and are prefixed
with the random seed of the run, e.g. ``random_seed_42_factual_graph_descriptions.json``.

LLM responses live in ``<results_dir>/`` and are named
``<explainer>_<model>_<dataset>[_<prompt_type>][_seed<seed>]_Response.json``,
where the prompt type and the seed are omitted for the defaults (standard prompt,
seed 42), so that the responses released with the paper keep their names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

DEFAULT_SEED = 42
DEFAULT_PROMPT_TYPE = "standard"

Side = Literal["factual", "counterfactual"]


def explainer_dir(data_dir: Path, dataset: str, explainer: str) -> Path:
    return Path(data_dir) / dataset / explainer


def graph_descriptions_path(data_dir: Path, dataset: str, explainer: str, seed: int, side: Side) -> Path:
    """Textual (incident) description of every factual or counterfactual graph."""
    return explainer_dir(data_dir, dataset, explainer) / f"random_seed_{seed}_{side}_graph_descriptions.json"


def target_records_path(data_dir: Path, dataset: str, explainer: str, seed: int, side: Side) -> Path:
    """Ground truth of the target nodes (node classification)."""
    return explainer_dir(data_dir, dataset, explainer) / f"random_seed_{seed}_{side}_target_dict_repr.json"


def graph_ground_truth_path(data_dir: Path, dataset: str, explainer: str, seed: int) -> Path:
    """Ground truth of the graph differences (graph classification)."""
    return explainer_dir(data_dir, dataset, explainer) / f"random_seed_{seed}_factual_dict.json"


def response_path(
    results_dir: Path,
    explainer: str,
    model_name: str,
    dataset: str,
    prompt_type: str = DEFAULT_PROMPT_TYPE,
    seed: int = DEFAULT_SEED,
) -> Path:
    parts = [explainer, model_name, dataset]
    if prompt_type != DEFAULT_PROMPT_TYPE:
        parts.append(prompt_type)
    if seed != DEFAULT_SEED:
        parts.append(f"seed{seed}")
    return Path(results_dir) / ("_".join(parts) + "_Response.json")


def metadata_path(responses_file: Path) -> Path:
    """Run settings, timings and skipped instances, saved next to the responses."""
    return Path(responses_file).with_suffix(".meta.json")

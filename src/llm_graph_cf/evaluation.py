"""Scoring of the LLM responses against the ground truth produced by the explainers."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_graph_cf import paths
from llm_graph_cf.metrics import GRAPH_METRICS, NODE_METRICS, Metric
from llm_graph_cf.parsing import extract_infos_dict
from llm_graph_cf.registry import Dataset, Explainer, Model

logger = logging.getLogger(__name__)

Record = dict[str, Any]


@dataclass
class ScoredInstance:
    prompt: str
    answer: Record
    truth: Record
    outcome: dict[str, bool]


@dataclass
class EvaluationResult:
    """Scores of one model on one dataset/explainer pair.

    ``instances`` only holds the instances whose answer could be parsed. Every
    score is divided by the number of ground-truth instances, so unanswered and
    unparsable instances count as failures.
    """

    model: str
    dataset: str
    explainer: str
    task: str
    metric_names: tuple[str, ...]
    n_instances: int
    n_answered: int = 0
    instances: dict[str, ScoredInstance] = field(default_factory=dict, repr=False)

    @property
    def n_parsed(self) -> int:
        return len(self.instances)

    @property
    def counts(self) -> dict[str, int]:
        return {name: sum(i.outcome[name] for i in self.instances.values()) for name in self.metric_names}

    @property
    def scores(self) -> dict[str, float]:
        if self.n_instances == 0:
            return dict.fromkeys(self.metric_names, 0.0)
        return {name: count / self.n_instances for name, count in self.counts.items()}

    def fully_correct(self) -> list[str]:
        """Instances on which every metric matches."""
        return [key for key, instance in self.instances.items() if all(instance.outcome.values())]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "dataset": self.dataset,
            "explainer": self.explainer,
            "instances": self.n_instances,
            "answered": self.n_answered,
            "parsed": self.n_parsed,
            "counts": self.counts,
            "scores": self.scores,
        }


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def merge_target_records(primary: Mapping[str, Record], fallback: Mapping[str, Record]) -> dict[str, Record]:
    """Combine the counterfactual and factual records of each target node.

    Fields that are empty in ``primary`` (``None``, ``""``, ``[]`` or ``{}``) are
    taken from ``fallback``. Instances missing from ``fallback`` are dropped.
    """
    merged: dict[str, Record] = {}
    for key, record in primary.items():
        if key not in fallback:
            logger.warning("Instance %s has no factual record: skipped.", key)
            continue
        merged[key] = {
            name: fallback[key].get(name) if _is_empty(value) else value for name, value in record.items()
        }
    return merged


def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def load_ground_truth(data_dir: Path, dataset: Dataset, explainer: Explainer, seed: int) -> dict[str, Record]:
    if dataset.task == "node":
        counterfactual = load_json(
            paths.target_records_path(data_dir, dataset.key, explainer.key, seed, "counterfactual")
        )
        factual = load_json(paths.target_records_path(data_dir, dataset.key, explainer.key, seed, "factual"))
        return merge_target_records(counterfactual, factual)
    return load_json(paths.graph_ground_truth_path(data_dir, dataset.key, explainer.key, seed))


def score_responses(
    responses: Mapping[str, Any],
    ground_truth: Mapping[str, Record],
    *,
    task: str,
    model: str,
    dataset: str,
    explainer: str,
) -> EvaluationResult:
    """Score ``responses`` (instance key -> ``[prompt, answer]``) against ``ground_truth``."""
    metrics: Mapping[str, Metric] = NODE_METRICS if task == "node" else GRAPH_METRICS
    result = EvaluationResult(
        model=model,
        dataset=dataset,
        explainer=explainer,
        task=task,
        metric_names=tuple(metrics),
        n_instances=len(ground_truth),
    )
    for key, response in responses.items():
        if key not in ground_truth:
            continue
        if not isinstance(response, list) or len(response) < 2 or not isinstance(response[1], str):
            continue
        result.n_answered += 1
        answer = extract_infos_dict(response[1])
        if answer is None:
            continue
        truth = ground_truth[key]
        result.instances[key] = ScoredInstance(
            prompt=response[0],
            answer=answer,
            truth=truth,
            outcome={name: metric(answer, truth) for name, metric in metrics.items()},
        )
    return result


def evaluate(
    model: Model,
    dataset: Dataset,
    explainer: Explainer,
    *,
    data_dir: Path,
    results_dir: Path,
    seed: int = paths.DEFAULT_SEED,
    prompt_type: str = paths.DEFAULT_PROMPT_TYPE,
) -> EvaluationResult:
    responses_file = paths.response_path(results_dir, explainer.key, model.name, dataset.key, prompt_type, seed)
    if not responses_file.is_file():
        raise FileNotFoundError(f"No responses of {model.name} in {responses_file}")
    return score_responses(
        load_json(responses_file),
        load_ground_truth(data_dir, dataset, explainer, seed),
        task=dataset.task,
        model=model.name,
        dataset=dataset.key,
        explainer=explainer.key,
    )


# --- Output ---------------------------------------------------------------------------------


def format_table(results: Sequence[EvaluationResult]) -> str:
    if not results:
        return ""
    metric_names = results[0].metric_names
    header = ["Model", "Answered", "Parsed", *metric_names]
    rows = [
        [
            r.model,
            f"{r.n_answered}/{r.n_instances}",
            f"{r.n_parsed}/{r.n_instances}",
            *(f"{r.scores[name]:.3f}" for name in metric_names),
        ]
        for r in results
    ]
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in [header, *rows])


def format_latex(results: Sequence[EvaluationResult]) -> str:
    """Table rows in LaTeX, preceded by a comment with the column order."""
    if not results:
        return ""
    metric_names = results[0].metric_names
    lines = ["% Model & " + " & ".join(metric_names) + r" \\"]
    lines += [" & ".join([r.model, *(f"{r.scores[n]:.3f}" for n in metric_names)]) + r" \\" for r in results]
    return "\n".join(lines)


def format_json(results: Sequence[EvaluationResult]) -> str:
    return json.dumps([r.to_dict() for r in results], indent=2)


def export_examples(result: EvaluationResult, out_dir: Path, *, figures: bool = False) -> Path:
    """Write the answers of ``result`` that match on every metric; optionally draw them.

    Returns the path of the JSON file with the examples.
    """
    keys = result.fully_correct()
    stem = f"{result.explainer}_{result.model}_{result.dataset}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    examples = {
        key: {
            "explanation": result.instances[key].answer.get("Natural_Language_Explanation"),
            "answer": result.instances[key].answer,
            "ground_truth": result.instances[key].truth,
        }
        for key in keys
    }
    examples_file = out_dir / f"{stem}_examples.json"
    with open(examples_file, "w", encoding="utf-8") as file:
        json.dump(examples, file, indent=2, ensure_ascii=False, default=str)

    if figures and result.task != "node":
        logger.warning("Figures are only drawn for node classification: none for %s.", result.dataset)
    elif figures:
        from llm_graph_cf.visualization import draw_target_neighbourhood, node_classes_from_prompt

        figures_dir = out_dir / stem
        figures_dir.mkdir(exist_ok=True)
        for key in keys:
            instance = result.instances[key]
            draw_target_neighbourhood(
                instance.truth, *node_classes_from_prompt(instance.prompt), figures_dir / f"{key}.png"
            )
    logger.info("%s: %d answers correct on every metric, written to %s", result.model, len(keys), examples_file)
    return examples_file

"""Command-line interface: ``python -m llm_graph_cf <command> --help``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from llm_graph_cf import paths
from llm_graph_cf.registry import DATASETS, EXPLAINERS, MODELS

logger = logging.getLogger("llm_graph_cf")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
        stream=sys.stderr,
    )
    try:
        return args.handler(args)
    except (ValueError, FileNotFoundError) as error:
        logger.error("%s", error)
        return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm_graph_cf",
        description="Natural-language explanations of graph counterfactuals with LLMs.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="print debug messages")
    commands = parser.add_subparsers(title="commands", required=True)
    _add_evaluate(commands)
    return parser


def _add_common(command: argparse.ArgumentParser) -> None:
    command.add_argument("--dataset", required=True, choices=DATASETS)
    command.add_argument("--explainer", required=True, choices=EXPLAINERS)
    command.add_argument("--seed", type=int, default=paths.DEFAULT_SEED, help="random seed of the run (default: %(default)s)")
    command.add_argument(
        "--prompt-type",
        default=paths.DEFAULT_PROMPT_TYPE,
        choices=("standard", "zero", "few"),
        help="instance prompt (default: %(default)s)",
    )
    command.add_argument("--data-dir", type=Path, default=Path("data"), help="explainer outputs (default: %(default)s)")
    command.add_argument(
        "--results-dir", type=Path, default=Path("data/results"), help="LLM responses (default: %(default)s)"
    )


def _add_evaluate(commands: argparse._SubParsersAction) -> None:
    command = commands.add_parser(
        "evaluate",
        help="score the LLM responses",
        description="Score the LLM responses against the ground truth of the explainer.",
    )
    _add_common(command)
    command.add_argument(
        "--model",
        nargs="+",
        metavar="MODEL",
        help=f"models to evaluate: {', '.join(MODELS)} or Hugging Face ids "
        "(default: every registered model with a response file)",
    )
    command.add_argument("--format", choices=("table", "latex", "json"), default="table", help="output format")
    command.add_argument("--output", type=Path, help="also write the scores to this JSON file")
    command.add_argument(
        "--examples-dir", type=Path, help="write the answers that are correct on every metric to this folder"
    )
    command.add_argument(
        "--figures", action="store_true", help="with --examples-dir, also draw them (needs matplotlib and networkx)"
    )
    command.set_defaults(handler=_run_evaluate)


def _run_evaluate(args: argparse.Namespace) -> int:
    from llm_graph_cf import evaluation
    from llm_graph_cf.registry import check_combination, get_dataset, get_explainer, resolve_model

    dataset, explainer = get_dataset(args.dataset), get_explainer(args.explainer)
    check_combination(dataset, explainer)
    if args.model:
        models = [resolve_model(name) for name in args.model]
    else:
        models = [
            m
            for m in MODELS.values()
            if paths.response_path(args.results_dir, explainer.key, m.name, dataset.key, args.prompt_type, args.seed).is_file()
        ]
        if not models:
            raise FileNotFoundError(f"No responses for {dataset.label} / {explainer.label} in {args.results_dir}")

    results = [
        evaluation.evaluate(
            model,
            dataset,
            explainer,
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            seed=args.seed,
            prompt_type=args.prompt_type,
        )
        for model in models
    ]
    formatter = {"table": evaluation.format_table, "latex": evaluation.format_latex, "json": evaluation.format_json}
    print(formatter[args.format](results))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(evaluation.format_json(results) + "\n", encoding="utf-8")
    if args.examples_dir:
        for result in results:
            evaluation.export_examples(result, args.examples_dir, figures=args.figures)
    return 0

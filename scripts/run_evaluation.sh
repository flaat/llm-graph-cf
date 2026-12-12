#!/usr/bin/env bash
# Score the LLM responses of every dataset/explainer pair.
# Extra options are passed to every call, e.g.:  scripts/run_evaluation.sh --format latex --seed 54
set -euo pipefail
cd "$(dirname "$0")/.."

for pair in cora:cf-gnn cora:cf-gnnfeatures citeseer:cf-gnn citeseer:cf-gnnfeatures aids:gnnexplainer; do
  dataset="${pair%%:*}"
  explainer="${pair##*:}"
  echo "== ${dataset} / ${explainer}"
  python -m llm_graph_cf evaluate --dataset "${dataset}" --explainer "${explainer}" "$@"
done

#!/usr/bin/env bash
# Generate the explanations of the open-source models of the paper for every
# dataset/explainer pair and seed. Needs Linux, a CUDA GPU and the "generation" extra.
# Extra options are passed to every call, e.g.:  scripts/run_generation.sh --limit 5
# Choose the seeds with SEEDS, e.g.:  SEEDS="42" scripts/run_generation.sh
set -euo pipefail
cd "$(dirname "$0")/.."

models=(qwen2.5-0.5b qwen2.5-1.5b qwen2.5-3b qwen2.5-7b qwen2.5-14b llama-3.1-8b llama-3.2-3b mistral-7b-v0.3 phi-3.5-mini)
pairs=(cora:cf-gnn cora:cf-gnnfeatures citeseer:cf-gnn citeseer:cf-gnnfeatures aids:gnnexplainer)
read -r -a seeds <<< "${SEEDS:-42 54 100}"

for seed in "${seeds[@]}"; do
  for pair in "${pairs[@]}"; do
    dataset="${pair%%:*}"
    explainer="${pair##*:}"
    if [[ ! -f "data/${dataset}/${explainer}/random_seed_${seed}_factual_graph_descriptions.json" ]]; then
      echo "Skipped ${dataset} / ${explainer} / seed ${seed}: the explainer outputs are missing." >&2
      continue
    fi
    for model in "${models[@]}"; do
      python -m llm_graph_cf generate --model "${model}" --dataset "${dataset}" --explainer "${explainer}" --seed "${seed}" "$@"
    done
  done
done

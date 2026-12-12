# Turning Graph Counterfactuals into Natural Language with Large Language Models

Code and data of the paper *Turning Graph Counterfactuals into Natural Language with Large Language Models*, accepted for publication in ACM Transactions on Knowledge Discovery from Data (TKDD). The paper extends *Natural Language Counterfactual Explanations for Graphs Using Large Language Models* (AISTATS 2025).

A counterfactual explainer finds a small change to a graph that changes the prediction of a graph neural network. A large language model (LLM) reads the original graph and its counterfactual and explains the change in natural language. It also fills a dictionary with the changes, which is scored against the output of the explainer.

## How it works

The pipeline has three stages:

| Stage | Command | Input | Output |
|---|---|---|---|
| 1. Counterfactuals | `explain-aids` for AIDS; external code for Cora and CiteSeer | dataset and GNN | `data/<dataset>/<explainer>/` |
| 2. Explanations | `generate` | text descriptions of the original and counterfactual graphs | `data/results/*_Response.json` |
| 3. Evaluation | `evaluate` | LLM answers and explainer output | scores as a table, LaTeX rows or JSON |

Datasets and explainers:

| Task | Dataset | Explainer | Counterfactual change |
|---|---|---|---|
| Node classification | Cora, CiteSeer | CF-GNNExplainer | removes edges |
| | | CF-GNNFeatures | changes node features |
| Graph classification | AIDS | GNNExplainer | removes edges and changes node attributes |

## Repository layout

```
src/llm_graph_cf/
├── registry.py            datasets, explainers and LLMs, with the sampling parameters of Table 1
├── knowledge_base.py      dataset descriptions given to the LLMs
├── prompts.py             system and instance prompts
├── explainers/
│   └── aids_gnnexplainer.py   stage 1 for AIDS
├── generation.py          stage 2, with vLLM
├── parsing.py             reads the dictionary in the LLM answers
├── metrics.py             TNI, CCI, FTNF, CFTNF, CFTNN (nodes); FTC, CTC, NDIFF, EDIFF (graphs)
├── evaluation.py          stage 3: scores, tables and examples
├── visualization.py       drawings of the examples
└── cli.py                 command-line interface
data/                      explainer outputs and LLM answers (see Data)
scripts/                   batch runs and the check for API keys
tests/                     tests, run without GPU or models
```

## Installation

You need Python 3.10 or later.

```bash
git clone https://github.com/flaat/llm-graph-cf.git
cd llm-graph-cf
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .
```

That is enough for the evaluation, which has no dependencies. The other stages need optional extras:

| Extra | Needed for | What it installs |
|---|---|---|
| `generation` | `generate` | vLLM 0.6.2, PyTorch 2.4.0, Transformers 4.45.1; needs Linux and an NVIDIA GPU with CUDA 12.1 |
| `explainer` | `explain-aids` | PyTorch 2.4.0 and PyTorch Geometric |
| `figures` | `evaluate --figures` | Matplotlib and NetworkX |
| `dev` | tests and checks | pytest, mypy and pre-commit |

For example: `pip install -e ".[generation]"`. To install `generation`, `explainer` and `figures` together, run `pip install -r requirements.txt`.

The Llama checkpoints are gated on Hugging Face. Accept their license on the model page, then log in with `huggingface-cli login` or set the `HF_TOKEN` environment variable.

## Usage

Every command lists its options with `--help`, for example `python -m llm_graph_cf evaluate --help`.

### 1. Counterfactuals

The Cora and CiteSeer counterfactuals come from external code. Their outputs are already in `data/`.

- CF-GNNExplainer: https://github.com/a-lucic/cf-gnnexplainer
- CF-GNNFeatures: the version of UCExplainer that only changes node features. Code: https://github.com/flaat/UCExplainer. Paper: npj Artificial Intelligence 2, 79 (2026), https://doi.org/10.1038/s44387-026-00135-w

For AIDS, train the GCN and run GNNExplainer:

```bash
python -m llm_graph_cf explain-aids --seed 42
```

The dataset is downloaded to `data/tudataset`, and the outputs are written to `data/aids/gnnexplainer/`.

### 2. Explanations

```bash
python -m llm_graph_cf generate --model qwen2.5-14b --dataset cora --explainer cf-gnn --seed 42
```

- **Model:** `--model` takes a key from the [model table](#models) or any Hugging Face checkpoint.
- **Sampling:** the default values are those of Table 1 of the paper. Change them with `--temperature`, `--top-p`, `--top-k`, `--repetition-penalty` and `--max-tokens`.
- **Quick test:** `--limit 5` explains only the first five instances.
- **All runs:** `scripts/run_generation.sh` runs the models of the paper on every dataset, explainer and seed.

### 3. Evaluation

```bash
python -m llm_graph_cf evaluate --dataset cora --explainer cf-gnn
```

The command scores every model with saved answers for that dataset and explainer, and prints a table.

- **Output format:** `--format latex` prints the rows of a LaTeX table; `--format json` prints counts and scores.
- **Examples:** `--examples-dir DIR` saves the answers that are right on every metric. For node classification, `--figures` also draws them.
- **All pairs:** `scripts/run_evaluation.sh` evaluates all five dataset and explainer pairs.

## Models

| Key | Hugging Face checkpoint | Temperature | Top-p | Top-k | Repetition penalty |
|---|---|---|---|---|---|
| `qwen2.5-0.5b`, `-1.5b`, `-3b`, `-7b`, `-14b` | `Qwen/Qwen2.5-<size>-Instruct-GPTQ-Int4` | 0.1 | 0.80 | 10 | 1.05 |
| `llama-3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | 0.1 | 0.85 | 40 | 1.05 |
| `llama-3.2-3b` | `meta-llama/Llama-3.2-3B-Instruct` | 0.2 | 0.80 | 50 | 1.00 |
| `mistral-7b-v0.3` | `mistralai/Mistral-7B-Instruct-v0.3` | 0.1 | 0.90 | 40 | 1.10 |
| `phi-3.5-mini` | `microsoft/Phi-3.5-mini-instruct` | 0.2 | 0.85 | 50 | 1.10 |
| `smollm2-1.7b` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 0.1 | 0.80 | 10 | 1.05 |

- **Answer length:** at most 2048 tokens for every model.
- **SmolLM2:** not part of the paper. Its answers are kept in `data/results`.
- **Not in this repository:** the paper also evaluates the DeepSeek-R1 distilled models, Llama-3.2-1B and Grok-4 (through the xAI API), with seeds 42, 54 and 100. This repository contains the code and the answers for the models above, with seed 42.

## Data

In `data/<dataset>/<explainer>/` there is one set of files per seed:

| File | Content |
|---|---|
| `random_seed_<seed>_factual_graph_descriptions.json` | description of each original graph, as given to the LLM |
| `random_seed_<seed>_counterfactual_graph_descriptions.json` | description of each counterfactual graph |
| `random_seed_<seed>_factual_target_dict_repr.json`, `random_seed_<seed>_counterfactual_target_dict_repr.json` | Cora and CiteSeer: what the LLM should report about the target node |
| `random_seed_<seed>_factual_dict.json` | AIDS: what the LLM should report about the changes |

In `data/results/`:

| File | Content |
|---|---|
| `<explainer>_<model>_<dataset>[_<prompt>][_seed<seed>]_Response.json` | prompt and LLM answer for each instance. The name omits the standard prompt and seed 42. |
| `<...>_Response.meta.json` | settings, timings and skipped instances of each run of `generate` |
| `best_response_*.json` | explanations exported by an earlier version of the evaluation |

## Metrics

Each metric is the share of instances that the LLM gets right. Answers that cannot be parsed count as wrong.

**Node classification** (Cora, CiteSeer):
- **TNI:** the target node.
- **CCI:** the class of the target node in the counterfactual graph.
- **FTNF, CFTNF:** the features of the target node, in the original and in the counterfactual graph.
- **CFTNN:** the neighbours of the target node in the counterfactual graph.
- **FTNN:** the neighbours of the target node in the original graph. The evaluation computes it, but the paper does not report it.

**Graph classification** (AIDS):
- **FTC, CTC:** the class of the original and of the counterfactual graph.
- **NDIFF, EDIFF:** the nodes and the edges that change.

The exact checks are in [`src/llm_graph_cf/metrics.py`](src/llm_graph_cf/metrics.py).

## Reproducibility

- **Seeds:** 42, 54 and 100, set with `--seed`.
- **Hardware of the paper:** AMD Ryzen 9 7900, 64 GB of RAM, NVIDIA RTX 4090 with 24 GB.
- **Run records:** each run of `generate` saves its settings, library versions and the time of every answer next to the answers.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests need no GPU and no model. Among other things, they check that the code:
- rebuilds exactly the prompts of the saved answers;
- rebuilds exactly the saved AIDS graph descriptions;
- gives the same scores on the saved answers.

## API keys and personal data

- **Where keys go:** keys and tokens go in environment variables, never in the code, for example `HF_TOKEN` for Hugging Face. Git ignores `.env` files.
- **Automatic check:** `scripts/check_secrets.py` looks for the keys of the main providers and for private keys. GitHub Actions runs it on the whole history at every push.
- **Check before each commit:** install the hook once with `pip install pre-commit` and `pre-commit install`.
- **Questionnaires:** the answers to the human-evaluation questionnaires contain personal data and are not in the repository.

## Citation

The authors, year and DOI will be added when the paper is published.

```bibtex
@article{llm-graph-cf,
  title   = {Turning Graph Counterfactuals into Natural Language with Large Language Models},
  author  = {TODO},
  journal = {ACM Transactions on Knowledge Discovery from Data},
  year    = {TODO},
  doi     = {TODO},
  note    = {Accepted for publication}
}
```

## Acknowledgements

This work was partially supported by the following project: GHOST – Protecting User Privacy from Community Detection in Social Networks (B83C24007070005), funded by Sapienza University of Rome through the "Progetti di Ricerca Grandi" program.

## License

The license has not been chosen yet.

"""Second stage of the pipeline: an LLM explains each factual/counterfactual pair.

The open-source models run locally with vLLM (Linux and a CUDA GPU are required).
Only this module imports vLLM, transformers and torch.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llm_graph_cf import paths
from llm_graph_cf.prompts import build_messages
from llm_graph_cf.registry import Dataset, Explainer, GenerationConfig, Model

logger = logging.getLogger(__name__)


def load_graph_descriptions(
    data_dir: Path, dataset: Dataset, explainer: Explainer, seed: int
) -> tuple[dict[str, str], dict[str, str]]:
    """Textual descriptions of the factual and counterfactual graphs, by instance key."""

    def load(side: paths.Side) -> dict[str, str]:
        with open(paths.graph_descriptions_path(data_dir, dataset.key, explainer.key, seed, side), encoding="utf-8") as f:
            return json.load(f)

    return load("factual"), load("counterfactual")


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def generate(
    model: Model,
    dataset: Dataset,
    explainer: Explainer,
    *,
    config: GenerationConfig,
    data_dir: Path,
    results_dir: Path,
    seed: int = paths.DEFAULT_SEED,
    prompt_type: str = paths.DEFAULT_PROMPT_TYPE,
    max_model_len: int = 16000,
    gpu_memory_utilization: float = 0.9,
    limit: int | None = None,
) -> Path:
    """Ask ``model`` to explain every instance and save the answers.

    Returns the path of the responses file (instance key -> ``[prompt, answer]``).
    Settings, timings and skipped instances are saved next to it
    (see :func:`llm_graph_cf.paths.metadata_path`).
    """
    import torch
    import transformers
    import vllm
    from tqdm import tqdm

    set_seed(seed)
    factual, counterfactual = load_graph_descriptions(data_dir, dataset, explainer, seed)
    keys = list(counterfactual)[:limit]

    tokenizer = transformers.AutoTokenizer.from_pretrained(model.hf_id)
    llm = vllm.LLM(
        model=model.hf_id,
        seed=seed,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_seqs=1,
    )
    sampling_params = vllm.SamplingParams(**asdict(config))

    responses: dict[str, tuple[str, str]] = {}
    seconds: dict[str, float] = {}
    skipped: dict[str, str] = {}
    for key in tqdm(keys, desc=f"{model.name} / {dataset.label} / {explainer.label}"):
        messages = build_messages(dataset, explainer, factual[key], counterfactual[key], prompt_type)
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        n_tokens = len(tokenizer(text).input_ids)
        if n_tokens >= max_model_len:
            skipped[key] = f"the prompt has {n_tokens} tokens, max_model_len is {max_model_len}"
            logger.warning("Instance %s skipped: %s", key, skipped[key])
            continue
        start = time.perf_counter()
        try:
            (output,) = llm.generate([text], sampling_params=sampling_params, use_tqdm=False)
        except (RuntimeError, ValueError, AssertionError) as error:  # e.g. CUDA out of memory
            skipped[key] = f"{type(error).__name__}: {error}"
            logger.warning("Instance %s skipped: %s", key, skipped[key])
            torch.cuda.empty_cache()
            continue
        seconds[key] = time.perf_counter() - start
        responses[key] = (output.prompt, output.outputs[0].text)
        logger.debug("Instance %s answered in %.1f s", key, seconds[key])

    responses_file = paths.response_path(results_dir, explainer.key, model.name, dataset.key, prompt_type, seed)
    responses_file.parent.mkdir(parents=True, exist_ok=True)
    _write_json(responses_file, responses)
    metadata: dict[str, Any] = {
        "model": model.hf_id,
        "dataset": dataset.key,
        "explainer": explainer.key,
        "prompt_type": prompt_type,
        "seed": seed,
        "sampling": asdict(config),
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "versions": {"vllm": vllm.__version__, "transformers": transformers.__version__, "torch": torch.__version__},
        "instances": len(keys),
        "answered": len(responses),
        "seconds": seconds,
        "skipped": skipped,
    }
    _write_json(paths.metadata_path(responses_file), metadata)
    logger.info("%d/%d answers saved to %s", len(responses), len(keys), responses_file)
    return responses_file


def _write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

import hashlib
import json
import re

import pytest

from llm_graph_cf import prompts
from llm_graph_cf.knowledge_base import CITESEER_DESCRIPTION
from llm_graph_cf.registry import DATASETS, EXPLAINERS, get_dataset, get_explainer


def test_the_system_prompt_asks_for_the_dictionary_of_the_task():
    node = prompts.system_prompt("node features", "node")
    graph = prompts.system_prompt("adjacency matrix", "graph")
    assert "generated via node features perturbation" in node
    assert "Target_Node_ID" in node and "Node_Differences" not in node
    assert "Edge_Differences" in graph and "Target_Node_ID" not in graph


def test_instance_prompts():
    standard = prompts.instance_prompt("standard", "<F>", "<CF>", "<KB>")
    assert standard.startswith("Given the factual graph: <F> and given the counterfactual example: <CF> ")
    assert "<KB>" not in prompts.instance_prompt("zero", "<F>", "<CF>", "<KB>")
    assert "Dataset Knwoledge: <KB>" in prompts.instance_prompt("few", "<F>", "<CF>", "<KB>")
    with pytest.raises(ValueError, match="Unknown prompt type"):
        prompts.instance_prompt("one-shot", "<F>", "<CF>", "<KB>")


def test_the_messages_use_the_dataset_and_the_explainer():
    system, user = prompts.build_messages(get_dataset("aids"), get_explainer("gnnexplainer"), "<F>", "<CF>")
    assert system["role"] == "system" and "Node_Differences" in system["content"]
    assert user["role"] == "user" and "AIDS dataset" in user["content"]


CHATML = re.compile(r"<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n(.*?)<\|im_end\|>", re.DOTALL)


@pytest.mark.parametrize(
    ("dataset", "explainer"),
    [(d.key, e) for d in DATASETS.values() for e in d.explainers],
)
def test_the_prompts_of_the_stored_responses_are_reproduced(data_dir, results_dir, dataset, explainer):
    """The code rebuilds, character by character, the prompts sent to Qwen2.5-14B."""
    ds, ex = get_dataset(dataset), get_explainer(explainer)
    # The stored AIDS responses were generated with the CiteSeer description; the code now uses the AIDS one.
    knowledge_base = CITESEER_DESCRIPTION if dataset == "aids" else ds.description
    folder = data_dir / dataset / explainer
    factual = json.loads((folder / "random_seed_42_factual_graph_descriptions.json").read_text(encoding="utf-8"))
    counterfactual = json.loads((folder / "random_seed_42_counterfactual_graph_descriptions.json").read_text(encoding="utf-8"))
    responses_file = results_dir / f"{explainer}_Qwen2.5-14B-Instruct-GPTQ-Int4_{dataset}_Response.json"
    responses = json.loads(responses_file.read_text(encoding="utf-8"))
    assert responses
    for key, (prompt, _) in responses.items():
        system, user = CHATML.search(prompt).groups()
        assert system == prompts.system_prompt(ex.perturbation, ds.task)
        assert user == prompts.instance_prompt("standard", factual[key], counterfactual[key], knowledge_base)


def test_the_prompt_texts_are_unchanged():
    """The prompts are inputs of the models: edit them only on purpose, then update this checksum."""
    texts = [prompts.STANDARD_PROMPT, prompts.ZERO_SHOT_PROMPT, prompts.FEW_SHOT_PROMPT]
    texts += [prompts.system_prompt(e.perturbation, t) for e in EXPLAINERS.values() for t in ("node", "graph")]
    texts += [d.description for d in DATASETS.values()]
    digest = hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()
    assert digest == "bea82a1e0515e6e2303d4d41c34483b661cdd4be42aa1edcc44439f290088d61"

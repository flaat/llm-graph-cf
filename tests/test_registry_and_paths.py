from pathlib import Path

import pytest

from llm_graph_cf import paths
from llm_graph_cf.registry import DATASETS, MODELS, check_combination, get_dataset, get_explainer, resolve_model


def test_registered_and_custom_models():
    assert resolve_model("phi-3.5-mini").hf_id == "microsoft/Phi-3.5-mini-instruct"
    assert resolve_model("phi-3.5-mini").size_b == 3.8
    custom = resolve_model("Qwen/Qwen2.5-7B-Instruct")
    assert custom.name == "Qwen2.5-7B-Instruct"
    with pytest.raises(ValueError, match="Unknown model"):
        resolve_model("qwen_7B")


def test_keys_are_unique_and_names_are_canonical():
    assert len({m.hf_id for m in MODELS.values()}) == len(MODELS)
    assert [d.label for d in DATASETS.values()] == ["Cora", "CiteSeer", "AIDS"]
    assert get_explainer("cf-gnnfeatures").label == "CF-GNNFeatures"


def test_explainer_must_match_the_dataset():
    check_combination(get_dataset("cora"), get_explainer("cf-gnn"))
    with pytest.raises(ValueError, match="not available"):
        check_combination(get_dataset("aids"), get_explainer("cf-gnn"))


def test_response_file_names():
    results = Path("data/results")
    assert paths.response_path(results, "cf-gnn", "Model", "cora") == results / "cf-gnn_Model_cora_Response.json"
    assert paths.response_path(results, "cf-gnn", "Model", "cora", "zero", 54) == (
        results / "cf-gnn_Model_cora_zero_seed54_Response.json"
    )


def test_every_stored_response_file_matches_the_convention(results_dir):
    expected = {
        paths.response_path(results_dir, explainer, model.name, dataset.key).name
        for dataset in DATASETS.values()
        for explainer in dataset.explainers
        for model in MODELS.values()
    }
    stored = {p.name for p in results_dir.glob("*_Response.json")}
    assert stored and stored <= expected


def test_explainer_outputs_exist_for_seed_42(data_dir):
    for dataset in DATASETS.values():
        for explainer in dataset.explainers:
            for side in ("factual", "counterfactual"):
                assert paths.graph_descriptions_path(data_dir, dataset.key, explainer, 42, side).is_file()
            if dataset.task == "graph":
                assert paths.graph_ground_truth_path(data_dir, dataset.key, explainer, 42).is_file()
            else:
                for side in ("factual", "counterfactual"):
                    assert paths.target_records_path(data_dir, dataset.key, explainer, 42, side).is_file()

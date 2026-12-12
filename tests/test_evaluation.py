import json

import pytest

from llm_graph_cf import evaluation
from llm_graph_cf.registry import get_dataset, get_explainer, resolve_model

GROUND_TRUTH = {
    "0": {"Factual_Target_Graph_Class": "a", "CounterFactual_Target_Graph_Class": "i",
          "Node_Differences": [1], "Edge_differences": []},
    "1": {"Factual_Target_Graph_Class": "i", "CounterFactual_Target_Graph_Class": "a",
          "Node_Differences": [2], "Edge_differences": []},
    "2": {"Factual_Target_Graph_Class": "a", "CounterFactual_Target_Graph_Class": "i",
          "Node_Differences": [], "Edge_differences": []},
}  # fmt: skip


def answer(factual_class, counterfactual_class):
    infos = {"Factual_Target_Graph_Class": factual_class, "CounterFactual_Target_Graph_Class": counterfactual_class}
    return ["<prompt>", f"```python\ninfos = {infos!r}\n```"]


def test_unanswered_and_unparsable_instances_count_as_failures():
    responses = {
        "0": answer("a", "i"),  # correct classes
        "1": ["<prompt>", "no dictionary"],  # unparsable
        "9": answer("a", "i"),  # not in the ground truth: ignored
    }  # instance "2" has no response
    result = evaluation.score_responses(
        responses, GROUND_TRUTH, task="graph", model="m", dataset="aids", explainer="gnnexplainer"
    )
    assert (result.n_instances, result.n_answered, result.n_parsed) == (3, 2, 1)
    assert result.counts == {"FTC": 1, "CTC": 1, "NDIFF": 0, "EDIFF": 0}
    assert result.scores["FTC"] == pytest.approx(1 / 3)


def test_merge_takes_empty_fields_from_the_factual_record():
    counterfactual = {"0": {"Target_Node_ID": 4, "Factual_Target_Node_Neighbors": [], "X": "kept"}, "1": {}}
    factual = {"0": {"Target_Node_ID": 4, "Factual_Target_Node_Neighbors": "1, 2", "X": "ignored"}}
    merged = evaluation.merge_target_records(counterfactual, factual)
    assert merged == {"0": {"Target_Node_ID": 4, "Factual_Target_Node_Neighbors": "1, 2", "X": "kept"}}


# Scores of the stored responses, as computed by the original evaluation script.
@pytest.mark.parametrize(
    ("dataset", "explainer", "model", "instances", "counts"),
    [
        ("aids", "gnnexplainer", "qwen2.5-14b", 97, {"FTC": 78, "CTC": 78, "NDIFF": 42, "EDIFF": 0}),
        ("aids", "gnnexplainer", "llama-3.1-8b", 97, {"FTC": 67, "CTC": 67, "NDIFF": 5, "EDIFF": 0}),
        ("cora", "cf-gnnfeatures", "qwen2.5-14b", 271,
         {"TNI": 195, "CCI": 195, "FTNF": 153, "CFTNF": 181, "CFTNN": 143, "FTNN": 142}),
        ("citeseer", "cf-gnn", "qwen2.5-14b", 26,
         {"TNI": 16, "CCI": 16, "FTNF": 9, "CFTNF": 9, "CFTNN": 15, "FTNN": 14}),
    ],
)  # fmt: skip
def test_scores_of_the_stored_responses(data_dir, results_dir, dataset, explainer, model, instances, counts):
    result = evaluation.evaluate(
        resolve_model(model), get_dataset(dataset), get_explainer(explainer), data_dir=data_dir, results_dir=results_dir
    )
    assert result.n_instances == instances
    assert result.counts == counts


def test_answers_without_explanation_do_not_break_the_evaluation(data_dir, results_dir, tmp_path):
    # Some answers of Qwen2.5-3B lack the explanation field (the original script crashed on them).
    result = evaluation.evaluate(
        resolve_model("qwen2.5-3b"), get_dataset("cora"), get_explainer("cf-gnn"),
        data_dir=data_dir, results_dir=results_dir,
    )  # fmt: skip
    examples_file = evaluation.export_examples(result, tmp_path)
    assert len(json.loads(examples_file.read_text(encoding="utf-8"))) == len(result.fully_correct())


def test_missing_response_file(data_dir, tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluation.evaluate(
            resolve_model("qwen2.5-14b"), get_dataset("cora"), get_explainer("cf-gnn"),
            data_dir=data_dir, results_dir=tmp_path,
        )  # fmt: skip


def test_output_formats():
    result = evaluation.score_responses(
        {"0": answer("a", "i")}, GROUND_TRUTH, task="graph", model="m", dataset="aids", explainer="gnnexplainer"
    )
    assert evaluation.format_table([result]).splitlines()[1].split() == ["m", "1/3", "1/3", "0.333", "0.333", "0.000", "0.000"]
    assert evaluation.format_latex([result]).splitlines() == [
        r"% Model & FTC & CTC & NDIFF & EDIFF \\",
        r"m & 0.333 & 0.333 & 0.000 & 0.000 \\",
    ]
    assert json.loads(evaluation.format_json([result]))[0]["counts"]["FTC"] == 1

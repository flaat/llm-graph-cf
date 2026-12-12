import json

from llm_graph_cf.cli import _build_parser, main


def test_evaluate_command(data_dir, results_dir, tmp_path, capsys):
    output = tmp_path / "scores.json"
    exit_code = main([
        "evaluate", "--dataset", "aids", "--explainer", "gnnexplainer", "--model", "qwen2.5-14b",
        "--data-dir", str(data_dir), "--results-dir", str(results_dir), "--format", "latex", "--output", str(output),
    ])  # fmt: skip
    assert exit_code == 0
    assert capsys.readouterr().out.splitlines()[-1] == r"Qwen2.5-14B-Instruct-GPTQ-Int4 & 0.804 & 0.804 & 0.433 & 0.000 \\"
    assert json.loads(output.read_text(encoding="utf-8"))[0]["counts"] == {"FTC": 78, "CTC": 78, "NDIFF": 42, "EDIFF": 0}


def test_evaluate_finds_every_stored_model(data_dir, results_dir, capsys):
    exit_code = main(["evaluate", "--dataset", "citeseer", "--explainer", "cf-gnn",
                      "--data-dir", str(data_dir), "--results-dir", str(results_dir)])  # fmt: skip
    assert exit_code == 0
    assert len(capsys.readouterr().out.splitlines()) == 1 + 5  # header and the five Qwen2.5 models


def test_user_errors_exit_with_code_2(data_dir, tmp_path):
    assert main(["evaluate", "--dataset", "aids", "--explainer", "cf-gnn"]) == 2
    assert main(["evaluate", "--dataset", "cora", "--explainer", "cf-gnn", "--results-dir", str(tmp_path)]) == 2


def test_the_explainer_defaults_are_those_of_the_original_script():
    args = _build_parser().parse_args(["explain-aids"])
    assert (args.seed, args.epochs, args.lr, args.batch_size) == (42, 99, 0.01, 32)
    assert (args.explainer_epochs, args.removed_edges) == (1000, 5)

from llm_graph_cf.parsing import extract_infos_dict


def test_dictionary_in_a_code_block():
    text = "Here it is:\n```python\ninfos = {'Target_Node_ID': '4', 'Factual_Target_Node_Neighbors': ['0', '5']}\n```\nDone."
    assert extract_infos_dict(text) == {"Target_Node_ID": "4", "Factual_Target_Node_Neighbors": ["0", "5"]}


def test_dictionary_without_code_block():
    text = "infos = {'Factual_Target_Graph_Class': 'a', 'Node_Differences': [1, 2]} and then some text"
    assert extract_infos_dict(text) == {"Factual_Target_Graph_Class": "a", "Node_Differences": [1, 2]}


def test_only_the_first_code_block_is_read():
    text = "```\nprint('hello')\n```\n```python\ninfos = {'Target_Node_ID': 1}\n```"
    assert extract_infos_dict(text) is None


def test_python_literals_are_supported():
    text = "```python\ninfos = {'Edge_Differences': [(1, 2), (3, 4)], 'Natural_Language_Explanation': None}\n```"
    assert extract_infos_dict(text) == {"Edge_Differences": [(1, 2), (3, 4)], "Natural_Language_Explanation": None}


def test_invalid_answers_give_none():
    assert extract_infos_dict("No dictionary here.") is None
    assert extract_infos_dict("```python\ninfos = {'a': undefined_name}\n```") is None
    assert extract_infos_dict("```python\ninfos = {1, 2, 3}\n```") is None  # a set, not a dictionary

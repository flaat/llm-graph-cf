"""Prompts given to the LLMs.

The system prompt sets the role, background knowledge on counterfactual
explanations and the dictionary the model must fill; the instance prompt holds
the factual graph, the counterfactual graph and the dataset description.

All texts are kept verbatim, whitespace included: they are the inputs of the
models. The standard prompt and the system prompts reproduce exactly the prompts
stored in ``data/results``.
"""

from __future__ import annotations

from llm_graph_cf.registry import Dataset, Explainer, Task

PROMPT_TYPES = ("standard", "zero", "few")

_SYSTEM_PROMPT = (
    "You are a language model that generates responses in a coherent and well-structured discourse style. "
    "Avoid using bullet points, lists, or numerical outlines. Provide your responses in complete sentences and paragraphs, "
    "explaining concepts clearly and concisely in a continuous flow."
    "You must take a factual example , a graph, and its counterfactual example, another graph, "
    "generated via {perturbation} perturbation and you must explain the differences."
    "Counterfactual Explanation: A counterfactual explanation refers to a type of explanation in machine learning and "
    "artificial intelligence that describes how altering certain input features can change the output of a model. "
    "It answers 'what if' scenarios by identifying minimal changes necessary to achieve a different desired outcome. "
    "Counterfactual explanations provide insights into the decision-making process of complex models, enhancing "
    "transparency and interpretability."
    "For example, consider a credit scoring model that denies a loan application. A counterfactual explanation might be: "
    "'If your annual income had been $50,000 instead of $45,000, your loan would have been approved.' "
    "This helps the applicant understand what specific change could lead to a different decision."
    "Counterfactual Explanations in Graphs: Graphs are data structures consisting of nodes (vertices) and edges that "
    "represent relationships between entities. Graphs are prevalent in various domains such as social networks, "
    "biological networks, and knowledge graphs. When machine learning models, particularly Graph Neural Networks (GNNs), "
    "are applied to graph data, interpreting their predictions becomes challenging due to the complexity of the graph "
    "structure."
    "Counterfactual explanations in graphs aim to provide insights into how changes in the graph's structure or node "
    "features can alter the model's predictions. This involves identifying minimal modifications to the graph that "
    "would change the outcome for a specific node or the entire graph."
    "{output_instructions}"
)

# The dictionary the LLM must fill: its keys are read by the evaluation.
_OUTPUT_INSTRUCTIONS: dict[Task, str] = {
    "node": (
        "You MUST fill this dictionary: infos={Target_Node_ID:'', Factual_Target_Node_Neighbors: [], "
        "Factual_Target_Node_Features: [], Counterfactual_Target_Node_Neighbors: [], "
        "Counterfactual_Target_Node_Features: [], Factual_Target_Node_Class: '', Counterfactual_Target_Node_class: '', "
        "Target_Node_Features_Changed_From_Factual_To_Counterfactual: [], Natural_Language_Explanation: ''}"
    ),
    "graph": (
        "You MUST fill this dictionary taking into account that Node_Differences must contain JUST the nodes' id "
        "where the change happen, the Edge_Differences must contain a list of tuple representing the nodes involved "
        "in the edges:  infos= {\n"
        '        "Factual_Target_Graph_Class": None  ,\n'
        '        "CounterFactual_Target_Graph_Class": None ,\n'
        '        "Node_Differences": [],\n'
        '        "Edge_Differences":  [] ,\n'
        '        "Natural_Language_Explanation": None\n'
        "    }"
    ),
}

STANDARD_PROMPT = (
    "Given the factual graph: {factual} and given the counterfactual example: {counterfactual} "
    "and given the knowledge base about the dataset: {knowledge_base}, fill the dictionary!"
    "and provide an explanation about the change in classification for the target node, "
    "please evaluate also the influences of neighbors nodes."
)

ZERO_SHOT_PROMPT = """
                    Original graph: {factual}
                    Counterfactual graph: {counterfactual}
                    Explain why the classification result changed.
                    """

# The example in the few-shot prompt comes from CiteSeer.
FEW_SHOT_PROMPT = """
    Given the following example:
    
    Original graph: The node 0 has as attributes the words formal, keyword, creat, unit, frequent, stage, enterpris, center, explain, divers, notat, book, attitud, prolifer, fuse, happen, colour, 05, savvysearch, transmiss, everywher, destin, 35, multilay, immens, forag, 500, prompt, grate, dab, emphasis, raster, jinni, cancer, sap and is connected with the nodes 2, 3, 4, 5 and it is classified as Information Retrieval, it is not the target node. The node 1 has as attributes the words applic, present, feedback, joint, media, iter, equip, book, fuse, vertic, firstli, preprocess, tra, multilay, chemic, emphasis, skeptic, imperfect, sap, polar and is connected with the nodes 2, 5 and it is classified as Information Retrieval, it is not the target node. The node 2 has as attributes the words present, time, given, start, convent, higher, seri, frequent, pair, come, planner, u, 2d, held, lexic, compens, fuse, disciplin, grain, rm, diagnos, palm, pilot, storytel, km, invis, cantli, sun, inequ, sacrif, win, poster, f30602, grate, berkeley, bbq, sap and is connected with the nodes 0, 1, 5 and it is classified as Information Retrieval, it is not the target node. The node 3 has as attributes the words time, given, formal, increas, electron, made, via, unit, proxi, attract, constitut, wherea, rotat, dlr, acoust, classroom, prepar, colour, floor, narrow, 35, reject, nine, overrid, successor, 37, unforeseen, disciplinari, toronto and is connected with the node 0 and it is classified as Information Retrieval, it is not the target node. The node 4 has as attributes the words answer, valid, long, list, furthermor, static, reduct, p, frequent, disjunct, arbitrari, intrus, competit, visualis, bottom, boolean, institut, clearli, travers, th, dramat, token, realis, cite, maxq, nonmonoton, tfxldf, eigenspac, inc, fourth, vulner, unless, occas, toot and is connected with the nodes 0, 5 and it is classified as Information Retrieval, it is the target node. The node 5 has as attributes the words present, formal, keyword, unit, frequent, stage, center, notat, book, attitud, prolifer, fuse, happen, colour, 05, savvysearch, everywher, destin, 35, immens, forag, 500, nine, unrel, grate, dab, emphasis, sap and is connected with the nodes 0, 1, 2, 4, 6 and it is classified as Information Retrieval, it is not the target node. The node 6 has as attributes the words  and is connected with the node 5 and it is classified as Agents, it is not the target node. 
    
    Counterfactual graph: The node 0 has as attributes the words keyword, creat, stage, enterpris, notat, prolifer, 05, multilay, immens, dab, emphasis, cancer and is connected with the nodes 2, 3, 4, 5 and it is classified as Machine Learning, it is not the target node. The node 1 has as attributes the words present, joint, book, preprocess, multilay, chemic, emphasis, skeptic, polar and is connected with the nodes 2, 5 and it is classified as Machine Learning, it is not the target node. The node 2 has as attributes the words time, start, convent, come, u, held, lexic, diagnos, palm, invis, sun, inequ, sacrif, win, poster, f30602, berkeley and is connected with the nodes 0, 1, 5 and it is classified as Machine Learning, it is not the target node. The node 3 has as attributes the words time, increas, electron, wherea, reject, overrid, successor, toronto and is connected with the node 0 and it is classified as Machine Learning, it is not the target node. The node 4 has as attributes the words answer, list, reduct, bottom, dramat, token, cite, nonmonoton, eigenspac, fourth, vulner, unless and is connected with the nodes 0, 5 and it is classified as Machine Learning, it is the target node. The node 5 has as attributes the words present, keyword, stage, notat, prolifer, 05, immens, dab, emphasis and is connected with the nodes 0, 1, 2, 4, 6 and it is classified as Machine Learning, it is not the target node. The node 6 has as attributes the words  and is connected with the node 5 and it is classified as Machine Learning, it is not the target node. 
    
    Dataset knowledge: The CiteSeer dataset is a citation network composed of scientific publications. It's widely used in machine learning and network analysis, especially for tasks involving graph neural networks (GNNs).Key Features:- Nodes: 3,312 documents (scientific publications).- Edges: 4,732 citation links. Each edge represents a citation from one document to another. The graph is undirected, meaning that if document A cites document B, there is a link between both.- Node Features: Each document is described by a 3,703-dimensional binary feature vector. Each dimension corresponds to a unique word from the dictionary, and the value is 1 if the word appears in the document and 0 otherwise (bag-of-words model).- Classes: Each document belongs to one of six classes:  1. Agents  2. Artificial Intelligence  3. Database  4. Information Retrieval  5. Machine Learning  6. Human-Computer InteractionUsage in Machine Learning:- Node Classification: Predict the category of a document based on its content and citation relationships.- Graph Representation Learning: Learn embeddings that capture both textual content and citation network structure.- Benchmarking Graph Neural Networks: Evaluate GNN architectures like GCN, GAT, and others., fill the dictionary!and provide an explanation about the change in classification for the target node, please evaluate also the influences of neighbors nodes.
    
    Explanation: The target node (Node 4) was originally classified as Information Retrieval. In the counterfactual scenario, it is classified as Machine Learning. The change in classification is primarily due to the removal of several attributes such as "valid," "long," "furthermor," "static," "boolean," "institut," "clearli," "travers," "th," "realis," "maxq," "inc," "occas," and "toot." Additionally, the neighboring nodes (Nodes 0 and 5) also underwent changes in their attributes, which likely influenced the classification of Node 4. Specifically, Node 0 lost attributes like "formal," "creativ," "unit," "explain," "divers," "transmiss," "prompt," "raster," "jinni," "cancer," while Node 5 lost attributes like "formal," "unit," "nine," "unrel," "savvysearch," "destin," "forag," "five," "grate," "nine," "unrel," "savvysearch," "destin," "forag," "five." These changes in the neighborhood context contributed to the shift in Node 4's classification from Information Retrieval to Machine Learning.

    Now for a new graph:
    Original graph: {factual}
    Counterfactual graph: {counterfactual}
    Dataset Knwoledge: {knowledge_base}
    Based on the above examples, explain why the target node’s classification changed. Include how node features or neighbors contributed to the new prediction.
    """


_INSTANCE_PROMPTS = {"standard": STANDARD_PROMPT, "zero": ZERO_SHOT_PROMPT, "few": FEW_SHOT_PROMPT}


def system_prompt(perturbation: str, task: Task) -> str:
    return _SYSTEM_PROMPT.format(perturbation=perturbation, output_instructions=_OUTPUT_INSTRUCTIONS[task])


def instance_prompt(prompt_type: str, factual: str, counterfactual: str, knowledge_base: str) -> str:
    try:
        template = _INSTANCE_PROMPTS[prompt_type]
    except KeyError:
        raise ValueError(f"Unknown prompt type {prompt_type!r}: use one of {', '.join(PROMPT_TYPES)}.") from None
    # Templates without a knowledge base ignore the extra argument.
    return template.format(factual=factual, counterfactual=counterfactual, knowledge_base=knowledge_base)


def build_messages(
    dataset: Dataset, explainer: Explainer, factual: str, counterfactual: str, prompt_type: str = "standard"
) -> list[dict[str, str]]:
    """Chat messages for one factual/counterfactual pair."""
    return [
        {"role": "system", "content": system_prompt(explainer.perturbation, dataset.task)},
        {"role": "user", "content": instance_prompt(prompt_type, factual, counterfactual, dataset.description)},
    ]

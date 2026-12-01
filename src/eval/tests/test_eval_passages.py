"""Eval dump passage reconstruction (Search-R1 ``<information>`` / AutoRefine ``<documents>``)."""

from src.eval.passages import reconstruct_retrieved_passages


def test_reconstruct_autorefine_documents_blocks() -> None:
    text = (
        "<think>need docs</think><search>q</search>\n\n"
        "<documents>Doc 1(Title: Paris) capital of France\n"
        "Doc 2(Title: Lyon) city in France</documents>\n\n"
        "<refine>Paris is the capital</refine><answer>Paris</answer>"
    )
    bag = reconstruct_retrieved_passages(text)
    assert bag == ["Paris\ncapital of France", "Lyon\ncity in France"]


def test_reconstruct_search_r1_information_blocks() -> None:
    text = "<information>Doc 1(Title: T) body text</information>"
    assert reconstruct_retrieved_passages(text) == ["T\nbody text"]

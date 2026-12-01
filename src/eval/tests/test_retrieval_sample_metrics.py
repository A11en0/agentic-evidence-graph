from src.eval.metrics.retrieval_metrics import (
    compute_sample_retrieval_metrics,
    dedupe_passage_texts,
    sample_retrieval_f1,
    sample_retrieval_precision,
    sample_retrieval_precision_soft,
    sample_retrieval_recall,
    sample_retrieval_recall_soft,
)


def test_dedupe_passage_texts_preserves_order():
    assert dedupe_passage_texts(["a", "a", "", "b", "a"]) == ["a", "b"]


def test_hard_recall_denominator_is_evidence_count():
    passages = ["aaa EVIDENCE_ONE bbb", "noise", "EVIDENCE_TWO only here"]
    evidence = ["EVIDENCE_ONE", "EVIDENCE_TWO"]
    assert sample_retrieval_recall(passages[:1], evidence) == 0.5
    assert sample_retrieval_recall(passages, evidence) == 1.0


def test_hard_precision_denominator_is_passage_count():
    passages = ["has E1", "unrelated", "has E2"]
    evidence = ["E1", "E2"]
    assert sample_retrieval_precision(passages[:2], evidence) == 0.5
    assert sample_retrieval_precision(passages, evidence) == 2 / 3


def test_soft_recall_and_precision_differ():
    passages = ["has E1", "unrelated", "has E2"]
    evidence = ["E1", "E2"]
    r_soft = sample_retrieval_recall_soft(passages, evidence)
    p_soft = sample_retrieval_precision_soft(passages, evidence)
    assert r_soft == 1.0
    assert abs(p_soft - 2 / 3) < 1e-9


def test_retrieval_f1_is_harmonic_mean_of_soft_scores():
    passages = ["has E1", "unrelated", "has E2"]
    evidence = ["E1", "E2"]
    r_soft = sample_retrieval_recall_soft(passages, evidence)
    p_soft = sample_retrieval_precision_soft(passages, evidence)
    expected = 2 * r_soft * p_soft / (r_soft + p_soft)
    assert abs(sample_retrieval_f1(passages, evidence) - expected) < 1e-9


def test_compute_sample_has_five_keys():
    m = compute_sample_retrieval_metrics(["has E1", "noise"], ["E1"])
    assert set(m) == {
        "retrieval_recall",
        "retrieval_precision",
        "retrieval_recall_soft",
        "retrieval_precision_soft",
        "retrieval_f1",
    }
    assert m["retrieval_recall"] == 1.0
    assert m["retrieval_precision"] == 0.5


def test_empty_evidence():
    m = compute_sample_retrieval_metrics(["p"], [])
    assert m["retrieval_recall"] == 1.0
    assert m["retrieval_precision"] == 0.0
    assert m["retrieval_recall_soft"] == 1.0
    assert m["retrieval_precision_soft"] == 0.0
    assert m["retrieval_f1"] == 0.0

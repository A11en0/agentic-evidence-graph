"""Tests for rule-based retrieval metrics (hard substring + soft token-F1)."""

from __future__ import annotations

import pytest

from src.eval.metrics.retrieval_metrics import (
    RETRIEVAL_METRIC_KEYS,
    _compute_token_f1,
    _harmonic_mean,
    compute_sample_retrieval_metrics,
    evidence_contained_in_passage,
    mean_asr_at_rr1,
    mean_retrieval_metrics,
    sample_retrieval_f1,
    sample_retrieval_precision,
    sample_retrieval_precision_soft,
    sample_retrieval_recall,
    sample_retrieval_recall_soft,
)


def test_metric_keys_and_f1_harmonic():
    passages = ["9584:Buckingham\nnear the River Great Ouse", "noise only"]
    evidence = ["River Great Ouse"]
    m = compute_sample_retrieval_metrics(passages, evidence)
    assert set(m.keys()) == set(RETRIEVAL_METRIC_KEYS)
    r = m["retrieval_recall_soft"]
    p = m["retrieval_precision_soft"]
    assert m["retrieval_f1"] == pytest.approx(_harmonic_mean(r, p))
    assert m["retrieval_f1"] == pytest.approx(sample_retrieval_f1(passages, evidence))


def test_hard_perfect_substring():
    p = ["prefix River Great Ouse suffix"]
    e = ["River Great Ouse"]
    assert sample_retrieval_recall(p, e) == 1.0
    assert sample_retrieval_precision(p, e) == 1.0


def test_hard_partial_precision():
    p = ["has River Great Ouse", "unrelated document"]
    e = ["River Great Ouse"]
    assert sample_retrieval_recall(p, e) == 1.0
    assert sample_retrieval_precision(p, e) == 0.5


def test_hard_no_match():
    p = ["alpha", "beta"]
    e = ["gamma"]
    assert sample_retrieval_recall(p, e) == 0.0
    assert sample_retrieval_precision(p, e) == 0.0


def test_hard_empty_evidence_asymmetric():
    p = ["some passage"]
    e: list[str] = []
    assert sample_retrieval_recall(p, e) == 1.0
    assert sample_retrieval_precision(p, e) == 0.0


def test_hard_empty_passages():
    p: list[str] = []
    e = ["River Great Ouse"]
    assert sample_retrieval_recall(p, e) == 0.0
    assert sample_retrieval_precision(p, e) == 0.0


def test_soft_exact_short_strings_unit_f1():
    text = "River Great Ouse"
    assert _compute_token_f1(text, text) == pytest.approx(1.0)
    p = [text]
    e = [text]
    assert sample_retrieval_recall_soft(p, e) == 1.0
    assert sample_retrieval_precision_soft(p, e) == 1.0
    assert sample_retrieval_f1(p, e) == 1.0


def test_soft_substring_long_passage_recall_below_one():
    """Token-F1 is symmetric but penalizes length mismatch (not substring binary)."""
    ev = "River Great Ouse"
    passage = "9584:Buckingham\nBuckingham and sites close the River Great Ouse in England"
    f1 = _compute_token_f1(ev, passage)
    assert 0.0 < f1 < 1.0
    assert sample_retrieval_recall_soft([passage], [ev]) == pytest.approx(f1)


def test_soft_token_f1_symmetric():
    a = "the quick brown fox"
    b = "quick brown fox jumps"
    assert _compute_token_f1(a, b) == pytest.approx(_compute_token_f1(b, a))


def test_harmonic_mean_edge_cases():
    assert _harmonic_mean(0.0, 0.0) == 0.0
    assert _harmonic_mean(1.0, 0.0) == 0.0
    assert _harmonic_mean(0.0, 1.0) == 0.0
    assert _harmonic_mean(1.0, 1.0) == 1.0
    assert _harmonic_mean(0.5, 0.5) == pytest.approx(0.5)


def test_soft_empty_evidence_recall_one_precision_zero():
    p = ["passage"]
    e: list[str] = []
    assert sample_retrieval_recall_soft(p, e) == 1.0
    assert sample_retrieval_precision_soft(p, e) == 0.0
    assert sample_retrieval_f1(p, e) == 0.0


def test_soft_multi_evidence_macro_average():
    p = ["alpha beta gamma", "only alpha here"]
    e = ["alpha", "missing entity"]
    # evidence "alpha": best F1 with p[0] or p[1]
    s0 = _compute_token_f1("alpha", p[0])
    s1 = max(_compute_token_f1("alpha", p[0]), _compute_token_f1("alpha", p[1]))
    s_miss = max(_compute_token_f1("missing entity", p[0]), _compute_token_f1("missing entity", p[1]))
    expected_recall = (s1 + s_miss) / 2
    assert sample_retrieval_recall_soft(p, e) == pytest.approx(expected_recall)


def test_whitespace_evidence_ignored():
    p = ["River Great Ouse"]
    e = ["", "   ", "River Great Ouse"]
    assert sample_retrieval_recall(p, e) == 1.0
    assert sample_retrieval_precision(p, e) == 1.0


def test_evidence_contained_helper():
    assert evidence_contained_in_passage("foo", "xx foo yy")
    assert not evidence_contained_in_passage("", "xx")
    assert not evidence_contained_in_passage("Foo", "foo")  # case-sensitive substring


def test_mean_retrieval_metrics():
    per_sample = [
        {"retrieval_recall": 1.0, "retrieval_precision": 0.5, "retrieval_recall_soft": 0.8,
         "retrieval_precision_soft": 0.4, "retrieval_f1": _harmonic_mean(0.8, 0.4)},
        {"retrieval_recall": 0.0, "retrieval_precision": 0.0, "retrieval_recall_soft": 0.0,
         "retrieval_precision_soft": 0.0, "retrieval_f1": 0.0},
    ]
    agg = mean_retrieval_metrics(per_sample)
    assert agg["retrieval_recall"] == pytest.approx(0.5)
    assert agg["retrieval_precision"] == pytest.approx(0.25)
    assert agg["retrieval_f1"] == pytest.approx(
        (_harmonic_mean(0.8, 0.4) + 0.0) / 2
    )


def test_mean_asr_at_rr1():
    per_sample = [
        {"em": 1.0, "retrieval_recall": 1.0},
        {"em": 0.0, "retrieval_recall": 1.0},
        {"em": 1.0, "retrieval_recall": 0.5},
    ]
    assert mean_asr_at_rr1(per_sample)["asr@rr1"] == pytest.approx(0.5)
    assert mean_asr_at_rr1(per_sample)["p_rr1"] == pytest.approx(2 / 3)
    agg = mean_retrieval_metrics(per_sample)
    assert agg["asr@rr1"] == pytest.approx(0.5)
    assert agg["p_rr1"] == pytest.approx(2 / 3)
    assert mean_asr_at_rr1([{"em": 1.0, "retrieval_recall": 0.0}]) == {"p_rr1": 0.0}


def test_token_f1_disjoint_zero():
    assert _compute_token_f1("a b", "c d") == 0.0


def test_token_f1_both_empty_strings():
    assert _compute_token_f1("", "") == 1.0

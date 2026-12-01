import numpy as np

from src.common.retrieval_http_client import topk_indices


def test_topk_indices_strict_global_order():
    scores = np.arange(20, dtype=float)[::-1]  # h0=19 ... h19=0
    indices = topk_indices(scores, 3)
    assert list(indices) == [0, 1, 2]


def test_topk_indices_does_not_skip_or_backfill():
    """Strict top-k: always the first k ranks, regardless of any 'blocked' notion."""
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    indices = topk_indices(scores, 3)
    assert list(indices) == [0, 1, 2]


def test_topk_indices_budget_capped_by_corpus():
    scores = np.array([0.3, 0.1])
    indices = topk_indices(scores, 5)
    assert list(indices) == [0, 1]


def test_topk_indices_empty():
    assert list(topk_indices(np.zeros(0), 3)) == []


def test_topk_indices_uses_row_order_at_tied_cutoff():
    scores = np.ones(10, dtype=float)
    assert list(topk_indices(scores, 3)) == [0, 1, 2]

"""Prune candidates = lowest-PPR passages after slicing off expand anchors."""

from __future__ import annotations


def _prune_rows(passages: list[dict], expand_top_k: int, prune_k: int) -> list[str]:
    return [row["passage_id"] for row in list(reversed(passages[expand_top_k:]))[:prune_k]]


def _row(passage_id: str, score: float) -> dict:
    return {"passage_id": passage_id, "score": score}


def test_prune_candidates_empty_when_all_are_expand_anchors():
    passages = [_row("p_1", 0.9), _row("p_2", 0.6), _row("p_3", 0.3)]
    assert _prune_rows(passages, expand_top_k=3, prune_k=3) == []


def test_prune_candidates_reverse_suffix_after_expand_anchors():
    passages = [
        _row("p_1", 0.9),
        _row("p_2", 0.7),
        _row("p_3", 0.5),
        _row("p_4", 0.2),
        _row("p_5", 0.1),
    ]
    assert _prune_rows(passages, expand_top_k=3, prune_k=3) == ["p_5", "p_4"]


def test_prune_candidates_seed_size_three_no_overlap():
    passages = [_row("p_1", 0.8), _row("p_2", 0.5), _row("p_3", 0.2)]
    assert _prune_rows(passages, expand_top_k=3, prune_k=3) == []

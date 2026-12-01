"""Rule-based retrieval metrics on retrieved passages vs gold ``evidence``.

Hard (substring containment):

- ``retrieval_recall``: hit rate over gold evidence (denom. non-empty evidence count).
- ``retrieval_precision``: hit rate over returned passages (denom. ``len(passages)``).

Soft (token-F1 after Search-R1 ``normalize_answer``):

- ``retrieval_recall_soft``: mean over evidence of ``max_passage token_f1(evidence, passage)``.
- ``retrieval_precision_soft``: mean over passages of ``max_evidence token_f1(evidence, passage)``.
- ``retrieval_f1``: harmonic mean of recall_soft and precision_soft.

Batch (requires per-sample ``em`` and ``retrieval_recall``):

- ``asr@rr1``: mean ``em`` over samples with ``retrieval_recall == 1.0``.
- ``p_rr1``: fraction of samples with ``retrieval_recall == 1.0``.

Passage bag:

- Metrics core reads ``retrieved_passages`` only (adapters fill it).
- Dense / Search-R1: top-k or search-union (answer-time bag).
- SandGraph: passages still in the working graph at answer time (prune removed).
"""

from __future__ import annotations

from typing import Any

from src.eval.metrics.search_r1_em import compute_token_f1


def dedupe_passage_texts(passages: list[str] | None) -> list[str]:
    """Preserve first-seen order while dropping empty / duplicate strings."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in passages or []:
        text = str(raw or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(str(raw))
    return out

RETRIEVAL_METRIC_KEYS = (
    "retrieval_recall",
    "retrieval_precision",
    "retrieval_recall_soft",
    "retrieval_precision_soft",
    "retrieval_f1",
)


def _harmonic_mean(a: float, b: float) -> float:
    if a <= 0.0 and b <= 0.0:
        return 0.0
    if a <= 0.0 or b <= 0.0:
        return 0.0
    return 2 * a * b / (a + b)


def _non_empty_evidence(evidence: list[str]) -> list[str]:
    return [str(e).strip() for e in evidence if str(e).strip()]


def evidence_contained_in_passage(evidence: str, passage: str) -> bool:
    """True if gold evidence text appears as a substring in the passage."""
    needle = evidence.strip()
    if not needle:
        return False
    return needle in passage


def sample_retrieval_recall(passages: list[str], evidence: list[str]) -> float:
    """Hit rate over gold evidence (denominator = ``len`` non-empty evidence)."""
    needles = _non_empty_evidence(evidence)
    if not needles:
        return 1.0
    if not passages:
        return 0.0
    hits = sum(
        1 for needle in needles if any(evidence_contained_in_passage(needle, p) for p in passages)
    )
    return hits / len(needles)


def sample_retrieval_precision(passages: list[str], evidence: list[str]) -> float:
    """Share of returned passages that hit at least one evidence (denominator = ``len(passages)``)."""
    if not passages:
        return 0.0
    needles = _non_empty_evidence(evidence)
    if not needles:
        return 0.0
    relevant = sum(
        1
        for p in passages
        if any(evidence_contained_in_passage(needle, p) for needle in needles)
    )
    return relevant / len(passages)


def sample_retrieval_recall_soft(passages: list[str], evidence: list[str]) -> float:
    """Mean over evidence of best token-F1 against any returned passage."""
    needles = _non_empty_evidence(evidence)
    if not needles:
        return 1.0
    if not passages:
        return 0.0
    scores = [max(compute_token_f1(needle, p) for p in passages) for needle in needles]
    return sum(scores) / len(scores)


def sample_retrieval_precision_soft(passages: list[str], evidence: list[str]) -> float:
    """Mean over passages of best token-F1 against any gold evidence."""
    if not passages:
        return 0.0
    needles = _non_empty_evidence(evidence)
    if not needles:
        return 0.0
    scores = [max(compute_token_f1(needle, p) for needle in needles) for p in passages]
    return sum(scores) / len(passages)


def sample_retrieval_f1(passages: list[str], evidence: list[str]) -> float:
    """Harmonic mean of :func:`sample_retrieval_recall_soft` and :func:`sample_retrieval_precision_soft`."""
    r = sample_retrieval_recall_soft(passages, evidence)
    p = sample_retrieval_precision_soft(passages, evidence)
    return _harmonic_mean(r, p)


def compute_sample_retrieval_metrics(
    passages: list[str],
    evidence: list[str],
) -> dict[str, float]:
    """Per-sample retrieval metrics for a passage bag vs gold ``evidence``."""
    return {
        "retrieval_recall": sample_retrieval_recall(passages, evidence),
        "retrieval_precision": sample_retrieval_precision(passages, evidence),
        "retrieval_recall_soft": sample_retrieval_recall_soft(passages, evidence),
        "retrieval_precision_soft": sample_retrieval_precision_soft(passages, evidence),
        "retrieval_f1": sample_retrieval_f1(passages, evidence),
    }


def _retrieval_recall_is_full(value: float) -> bool:
    return float(value) >= 1.0 - 1e-9


def mean_asr_at_rr1(per_sample: list[dict[str, Any]]) -> dict[str, float]:
    """``p_rr1`` and ``asr@rr1`` for hard ``retrieval_recall == 1.0``."""
    with_recall = [r for r in per_sample if "retrieval_recall" in r]
    if not with_recall:
        return {}
    subset = [r for r in with_recall if _retrieval_recall_is_full(r["retrieval_recall"])]
    out: dict[str, float] = {"p_rr1": len(subset) / len(with_recall)}
    if subset and all("em" in r for r in subset):
        out["asr@rr1"] = sum(float(r["em"]) for r in subset) / len(subset)
    return out


def mean_retrieval_metrics(per_sample: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in RETRIEVAL_METRIC_KEYS:
        vals = [float(r[key]) for r in per_sample if key in r]
        if vals:
            out[key] = sum(vals) / len(vals)
    out.update(mean_asr_at_rr1(per_sample))
    return out

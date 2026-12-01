"""Agent tool-behavior metrics (SandGraph / Search-R1).

Core retrieval metrics use one bag per question: ``retrieved_passages``
(also written as ``retrieval_union_passages`` for dump readers).

- Search-R1: union of ``search_results`` across search steps.
- SandGraph: working-graph passages at answer time (expand then prune).

Per-sample checks live in ``*_trajectory_checks``; globals are micro rates / per-question means.
"""

from __future__ import annotations

from typing import Any

from src.eval.metrics.retrieval_metrics import (
    dedupe_passage_texts,
    evidence_contained_in_passage,
    sample_retrieval_recall,
)

# Per-sample summary field names (shared across baselines where applicable).
RETRIEVAL_STEPS = "retrieval_steps"
RETRIEVAL_PASSAGES_TOTAL = "retrieval_passages_total"
RETRIEVAL_EVIDENCE_HITS = "retrieval_evidence_hits"
RETRIEVAL_STEPS_WITH_EVIDENCE_HIT = "retrieval_steps_with_evidence_hit"
RETRIEVAL_EVIDENCE_PRECISION = "retrieval_evidence_precision"
RETRIEVAL_STEP_SUCCESS_RATE = "retrieval_step_success_rate"
PRUNE_PASSAGES_TOTAL = "prune_passages_total"
FINAL_EVIDENCE_RECALL = "final_evidence_recall"

# Per-question agent loop outcome (SandGraph eval trajectories).
AGENT_TRAJECTORY_TYPE = "agent_trajectory_type"
AGENT_LOOP_EXIT_REASON = "agent_loop_exit_reason"
TRAJECTORY_AGENT_ANSWER = "agent_answer"
TRAJECTORY_FORMAT_ERROR = "format_error"
TRAJECTORY_MAX_TURNS_FALLBACK = "max_turns_fallback"
TRAJECTORY_OTHER = "other"

_AGENT_TRAJECTORY_COUNT_KEYS = {
    TRAJECTORY_AGENT_ANSWER: "agent_trajectory_agent_answer_count",
    TRAJECTORY_FORMAT_ERROR: "agent_trajectory_format_error_count",
    TRAJECTORY_MAX_TURNS_FALLBACK: "agent_trajectory_max_turns_fallback_count",
    TRAJECTORY_OTHER: "agent_trajectory_other_count",
}
_AGENT_TRAJECTORY_RATE_KEYS = {
    TRAJECTORY_AGENT_ANSWER: "agent_trajectory_agent_answer_rate",
    TRAJECTORY_FORMAT_ERROR: "agent_trajectory_format_error_rate",
    TRAJECTORY_MAX_TURNS_FALLBACK: "agent_trajectory_max_turns_fallback_rate",
    TRAJECTORY_OTHER: "agent_trajectory_other_rate",
}

_SANDGRAPH_RETRIEVAL_TOOLS = frozenset({"expand"})


def _safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _evidence_needles(evidence: list[str]) -> list[str]:
    return [str(span).strip() for span in evidence if str(span).strip()]


def _search_result_passage(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("passage", "") or "")
    return str(item or "")


def _passage_text_hits_evidence(passage_text: str, evidence: list[str]) -> bool:
    needles = _evidence_needles(evidence)
    if not needles:
        return False
    return any(evidence_contained_in_passage(needle, passage_text) for needle in needles)


def finalize_retrieval_checks(summary: dict[str, Any]) -> None:
    """Compute rate fields from count fields on a per-sample summary dict."""
    steps = int(summary.get(RETRIEVAL_STEPS, 0))
    passages = int(summary.get(RETRIEVAL_PASSAGES_TOTAL, 0))
    hits = int(summary.get(RETRIEVAL_EVIDENCE_HITS, 0))
    steps_hit = int(summary.get(RETRIEVAL_STEPS_WITH_EVIDENCE_HIT, 0))
    summary[RETRIEVAL_EVIDENCE_PRECISION] = _safe_rate(hits, passages)
    summary[RETRIEVAL_STEP_SUCCESS_RATE] = _safe_rate(steps_hit, steps)


def summarize_search_r1_trajectory_checks(
    trajectory: list[Any], evidence: list[str]
) -> dict[str, Any]:
    """Per-question checks; one **search** = one retrieval step."""
    summary: dict[str, Any] = {
        RETRIEVAL_STEPS: 0,
        RETRIEVAL_PASSAGES_TOTAL: 0,
        RETRIEVAL_EVIDENCE_HITS: 0,
        RETRIEVAL_STEPS_WITH_EVIDENCE_HIT: 0,
    }

    for step in trajectory:
        if not isinstance(step, dict) or step.get("action") != "search":
            continue
        summary[RETRIEVAL_STEPS] += 1
        n_results = int(step.get("retrieval_passage_count", step.get("search_result_count", 0)))
        hit_map = step.get("retrieval_evidence_hit_passage_indices")
        if hit_map is None:
            hit_map = step.get("search_evidence_hit_passage_indices")
        n_hits = len(hit_map) if isinstance(hit_map, dict) else 0
        summary[RETRIEVAL_PASSAGES_TOTAL] += n_results
        summary[RETRIEVAL_EVIDENCE_HITS] += n_hits
        if n_hits > 0:
            summary[RETRIEVAL_STEPS_WITH_EVIDENCE_HIT] += 1

    finalize_retrieval_checks(summary)
    return summary


def collect_search_r1_retrieval_union_passages(row: dict[str, Any]) -> list[str]:
    """Union of passages returned by every successful search (deduped, first-seen)."""
    texts: list[str] = []
    trajectory = row.get("search_r1_trajectory")
    if isinstance(trajectory, list):
        for step in trajectory:
            if not isinstance(step, dict) or step.get("action") != "search":
                continue
            for item in step.get("search_results") or []:
                passage = _search_result_passage(item)
                if passage:
                    texts.append(passage)
    if texts:
        return dedupe_passage_texts(texts)
    return dedupe_passage_texts(list(row.get("retrieved_passages") or []))


def _replay_sandgraph_graph_passages(trajectory: list[Any]) -> list[str]:
    """Replay expand/prune to the answer-time working graph (id order, first-seen texts)."""
    id_to_text: dict[str, str] = {}
    order: list[str] = []
    present: set[str] = set()
    for step in trajectory:
        if not isinstance(step, dict):
            continue
        tool = step.get("tool_call")
        ok = step.get("ok", True)
        if tool == "expand" and ok:
            ids = [str(x).strip() for x in (step.get("new_passage_ids") or []) if str(x).strip()]
            texts = list(step.get("retrieval_passage_texts") or [])
            for i, pid in enumerate(ids):
                if i < len(texts) and str(texts[i]).strip():
                    id_to_text[pid] = str(texts[i])
                if pid not in present:
                    present.add(pid)
                    order.append(pid)
        elif tool == "prune" and ok:
            drop = {
                str(x).strip()
                for x in ((step.get("arguments") or {}).get("passage_ids") or [])
                if str(x).strip()
            }
            present -= drop
            order = [pid for pid in order if pid in present]
    return [id_to_text[pid] for pid in order if pid in id_to_text and str(id_to_text[pid]).strip()]


def collect_sandgraph_active_graph_passages(row: dict[str, Any]) -> list[str]:
    """Answer-time working-graph passages (expand then prune).

    If a trajectory is present, replay is authoritative even when the graph is empty
    (all passages pruned). Otherwise fall back to dump bags.
    """
    trajectory = resolve_sandgraph_trajectory(row)
    if trajectory:
        return dedupe_passage_texts(_replay_sandgraph_graph_passages(trajectory))
    return dedupe_passage_texts(list(row.get("retrieved_passages") or []))


def augment_search_r1_trajectory_evidence_hits(row: dict[str, Any], evidence: list[str]) -> None:
    """Mutates ``row``: per-search retrieval hits + ``search_r1_trajectory_checks``."""
    trajectory = row.get("search_r1_trajectory")
    if not isinstance(trajectory, list) or not trajectory:
        row["retrieval_union_passages"] = collect_search_r1_retrieval_union_passages(row)
        return

    needles = _evidence_needles(evidence)
    for step in trajectory:
        if not isinstance(step, dict) or step.get("action") != "search":
            continue
        results = step.get("search_results") or []
        hit_map: dict[str, int] = {}
        passage_texts: list[str] = []
        for rank, item in enumerate(results):
            passage = _search_result_passage(item)
            if passage:
                passage_texts.append(passage)
            if needles and any(evidence_contained_in_passage(needle, passage) for needle in needles):
                hit_map[f"rank_{rank}"] = rank
        step["retrieval_passage_texts"] = passage_texts
        step["retrieval_evidence_hit_passage_indices"] = hit_map
        step["retrieval_passage_count"] = len(results)
        step["retrieval_evidence_hit_count"] = len(hit_map)
        step["retrieval_step_has_evidence_hit"] = bool(hit_map)

    row["search_r1_trajectory"] = trajectory
    row["search_r1_trajectory_checks"] = summarize_search_r1_trajectory_checks(trajectory, evidence)
    union = collect_search_r1_retrieval_union_passages(row)
    row["retrieved_passages"] = union
    row["retrieval_union_passages"] = union


def summarize_sandgraph_retrieval_checks(
    trajectory: list[Any],
    graph_passages: list[str],
    evidence: list[str],
    *,
    messages: list[Any] | None = None,
) -> dict[str, Any]:
    """Per-question checks from the answer-time working-graph bag."""
    del messages  # prune harm / graph snapshots removed; keep kw for callers
    steps = 0
    prune_passages_total = 0
    for step in trajectory:
        if not isinstance(step, dict):
            continue
        tool = step.get("tool_call")
        if tool in _SANDGRAPH_RETRIEVAL_TOOLS:
            if step.get("oracle"):
                continue
            steps += 1
        elif tool == "prune":
            ids = (step.get("arguments") or {}).get("passage_ids") or []
            if isinstance(ids, (list, tuple)):
                prune_passages_total += sum(1 for x in ids if str(x or "").strip())

    n_passages = len(graph_passages)
    n_hits = sum(
        1 for passage in graph_passages if _passage_text_hits_evidence(passage, evidence)
    )

    summary: dict[str, Any] = {
        RETRIEVAL_STEPS: steps,
        RETRIEVAL_PASSAGES_TOTAL: n_passages,
        RETRIEVAL_EVIDENCE_HITS: n_hits,
        RETRIEVAL_STEPS_WITH_EVIDENCE_HIT: steps if n_hits > 0 else 0,
        PRUNE_PASSAGES_TOTAL: prune_passages_total,
        FINAL_EVIDENCE_RECALL: sample_retrieval_recall(graph_passages, evidence),
    }
    finalize_retrieval_checks(summary)
    return summary


def resolve_sandgraph_trajectory(row: dict[str, Any]) -> list[Any] | None:
    """Return the agent trajectory list, normalizing legacy keys onto the row."""
    trajectory = row.get("sandgraph_pipeline_agent_trajectory")
    if trajectory is None:
        trajectory = row.get("sandgraph_p2_agent_trajectory")
        if trajectory is not None:
            row["sandgraph_pipeline_agent_trajectory"] = trajectory
    if trajectory is None and "sandgraph_p2_agent_trace" in row:
        trajectory = row["sandgraph_p2_agent_trace"]
        row["sandgraph_pipeline_agent_trajectory"] = trajectory
    if not isinstance(trajectory, list) or not trajectory:
        return None
    return trajectory


def augment_sandgraph_pipeline_trajectory_evidence_hits(
    row: dict[str, Any], evidence: list[str]
) -> None:
    """Mutates ``row``: working-graph bag + trajectory checks."""
    trajectory = resolve_sandgraph_trajectory(row)
    bag = collect_sandgraph_active_graph_passages(row)
    row["retrieval_union_passages"] = bag
    row["retrieved_passages"] = bag
    if trajectory is None:
        return

    messages = row.get("sandgraph_pipeline_messages") or row.get("sandgraph_pipeline_state_steps")
    if not isinstance(messages, list):
        messages = []

    checks = summarize_sandgraph_retrieval_checks(
        trajectory, bag, evidence, messages=messages
    )
    enrich_agent_trajectory_outcome_checks(checks, row)
    row["sandgraph_pipeline_agent_trajectory"] = trajectory
    row["sandgraph_pipeline_trajectory_checks"] = checks


def aggregate_agent_retrieval_behavior(
    dump_rows: list[dict[str, Any]],
    *,
    checks_key: str,
    include_prune: bool = False,
    include_final_recall: bool = False,
) -> dict[str, float]:
    """Micro-aggregate rates; count fields reported as per-question means."""
    retrieval_steps = 0
    passages_total = 0
    evidence_hits = 0
    steps_with_hit = 0
    prune_passages_total = 0
    final_recall_vals: list[float] = []
    n_questions = 0

    for row in dump_rows:
        chk = row.get(checks_key)
        if not isinstance(chk, dict):
            continue
        n_questions += 1
        legacy_steps = int(chk.get("expand_steps", 0))
        retrieval_steps += int(chk.get(RETRIEVAL_STEPS, legacy_steps))
        passages_total += int(
            chk.get(
                RETRIEVAL_PASSAGES_TOTAL,
                chk.get("expand_new_passages_total", 0),
            )
        )
        evidence_hits += int(
            chk.get(
                RETRIEVAL_EVIDENCE_HITS,
                chk.get("expand_new_evidence_passages", 0),
            )
        )
        steps_with_hit += int(
            chk.get(
                RETRIEVAL_STEPS_WITH_EVIDENCE_HIT,
                chk.get("expand_recalls_new_evidence", 0),
            )
        )
        if include_prune:
            prune_passages_total += int(chk.get(PRUNE_PASSAGES_TOTAL, 0))
        if include_final_recall:
            val = chk.get(FINAL_EVIDENCE_RECALL)
            if isinstance(val, (int, float)):
                final_recall_vals.append(float(val))

    out: dict[str, float] = {}
    prec = _safe_rate(evidence_hits, passages_total)
    succ = _safe_rate(steps_with_hit, retrieval_steps)
    if prec is not None:
        out["agent_retrieval_evidence_precision"] = prec
    if succ is not None:
        out["agent_retrieval_step_success_rate"] = succ
    if n_questions > 0:
        out["agent_mean_retrieval_steps_per_question"] = retrieval_steps / n_questions
        out["agent_mean_retrieval_passages_per_question"] = passages_total / n_questions
        out["agent_mean_retrieval_evidence_hits_per_question"] = evidence_hits / n_questions

    if include_prune and n_questions > 0:
        out["agent_mean_prune_passages_per_question"] = prune_passages_total / n_questions

    if include_final_recall and final_recall_vals:
        out["agent_final_evidence_recall"] = sum(final_recall_vals) / len(final_recall_vals)

    return out


def has_direct_agent_answer(trajectory: list[Any]) -> bool:
    """True when the agent called ``answer`` without a fallback flag."""
    return any(
        isinstance(step, dict)
        and step.get("tool_call") == "answer"
        and not (step.get("arguments") or {}).get("_fallback")
        for step in trajectory
    )


def classify_agent_trajectory_type(row: dict[str, Any]) -> str:
    """Classify one SandGraph eval row into the three main trajectory buckets."""
    meta = row.get("sandgraph_pipeline_agent_meta") or {}
    exit_reason = str(meta.get("loop_exit_reason") or "")
    trajectory = resolve_sandgraph_trajectory(row) or []

    if exit_reason == "assistant_no_actions":
        return TRAJECTORY_FORMAT_ERROR
    if exit_reason in ("max_rounds_exhausted", "final_turn_no_answer"):
        return TRAJECTORY_MAX_TURNS_FALLBACK
    if exit_reason == "answered" and (not trajectory or has_direct_agent_answer(trajectory)):
        return TRAJECTORY_AGENT_ANSWER
    return TRAJECTORY_OTHER


def enrich_agent_trajectory_outcome_checks(checks: dict[str, Any], row: dict[str, Any]) -> None:
    """Attach per-question trajectory outcome fields to ``checks``."""
    meta = row.get("sandgraph_pipeline_agent_meta") or {}
    checks[AGENT_LOOP_EXIT_REASON] = str(meta.get("loop_exit_reason") or "")
    checks[AGENT_TRAJECTORY_TYPE] = classify_agent_trajectory_type(row)


def aggregate_agent_trajectory_distribution(dump_rows: list[dict[str, Any]]) -> dict[str, float]:
    """Count and rate the three main SandGraph agent trajectory outcomes."""
    counts = {count_key: 0 for count_key in _AGENT_TRAJECTORY_COUNT_KEYS.values()}
    n_questions = 0

    for row in dump_rows:
        meta = row.get("sandgraph_pipeline_agent_meta")
        if not isinstance(meta, dict):
            continue
        n_questions += 1
        traj_type = classify_agent_trajectory_type(row)
        count_key = _AGENT_TRAJECTORY_COUNT_KEYS.get(
            traj_type, _AGENT_TRAJECTORY_COUNT_KEYS[TRAJECTORY_OTHER]
        )
        counts[count_key] += 1

    out: dict[str, float] = {}
    for traj_type, count_key in _AGENT_TRAJECTORY_COUNT_KEYS.items():
        out[count_key] = float(counts[count_key])
        rate = _safe_rate(counts[count_key], n_questions)
        if rate is not None:
            out[_AGENT_TRAJECTORY_RATE_KEYS[traj_type]] = rate
    out["agent_trajectory_n_questions"] = float(n_questions)
    return out


def aggregate_sandgraph_agent_behavior(dump_rows: list[dict[str, Any]]) -> dict[str, float]:
    out = aggregate_agent_retrieval_behavior(
        dump_rows,
        checks_key="sandgraph_pipeline_trajectory_checks",
        include_prune=True,
        include_final_recall=True,
    )
    out.update(aggregate_agent_trajectory_distribution(dump_rows))
    return out


def aggregate_search_r1_agent_behavior(dump_rows: list[dict[str, Any]]) -> dict[str, float]:
    return aggregate_agent_retrieval_behavior(
        dump_rows,
        checks_key="search_r1_trajectory_checks",
    )

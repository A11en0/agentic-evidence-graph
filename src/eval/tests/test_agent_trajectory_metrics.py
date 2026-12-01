"""Tests for SandGraph agent trajectory outcome metrics."""

from __future__ import annotations

from src.eval.metrics.agent_behavior_metrics import (
    TRAJECTORY_AGENT_ANSWER,
    TRAJECTORY_FORMAT_ERROR,
    TRAJECTORY_MAX_TURNS_FALLBACK,
    TRAJECTORY_OTHER,
    aggregate_agent_trajectory_distribution,
    classify_agent_trajectory_type,
    enrich_agent_trajectory_outcome_checks,
    has_direct_agent_answer,
)


def _row(*, exit_reason: str, trajectory: list[dict] | None = None) -> dict:
    return {
        "sandgraph_pipeline_agent_meta": {"loop_exit_reason": exit_reason},
        "sandgraph_pipeline_agent_trajectory": trajectory or [],
    }


def test_has_direct_agent_answer():
    assert has_direct_agent_answer(
        [{"tool_call": "answer", "arguments": {"final_answer": "x"}}]
    )
    assert not has_direct_agent_answer(
        [{"tool_call": "answer", "arguments": {"final_answer": "x", "_fallback": True}}]
    )


def test_classify_agent_trajectory_type():
    assert (
        classify_agent_trajectory_type(
            _row(
                exit_reason="answered",
                trajectory=[{"tool_call": "answer", "arguments": {"final_answer": "x"}}],
            )
        )
        == TRAJECTORY_AGENT_ANSWER
    )
    assert (
        classify_agent_trajectory_type(_row(exit_reason="assistant_no_actions"))
        == TRAJECTORY_FORMAT_ERROR
    )
    assert (
        classify_agent_trajectory_type(_row(exit_reason="max_rounds_exhausted"))
        == TRAJECTORY_MAX_TURNS_FALLBACK
    )
    assert (
        classify_agent_trajectory_type(_row(exit_reason="final_turn_no_answer"))
        == TRAJECTORY_MAX_TURNS_FALLBACK
    )
    assert (
        classify_agent_trajectory_type(_row(exit_reason="context_length_exceeded"))
        == TRAJECTORY_OTHER
    )


def test_enrich_agent_trajectory_outcome_checks():
    row = _row(
        exit_reason="assistant_no_actions",
        trajectory=[{"tool_call": "seed", "arguments": {}}],
    )
    checks: dict = {}
    enrich_agent_trajectory_outcome_checks(checks, row)
    assert checks["agent_trajectory_type"] == TRAJECTORY_FORMAT_ERROR
    assert checks["agent_loop_exit_reason"] == "assistant_no_actions"


def test_aggregate_agent_trajectory_distribution():
    rows = [
        _row(
            exit_reason="answered",
            trajectory=[{"tool_call": "answer", "arguments": {"final_answer": "a"}}],
        ),
        _row(exit_reason="assistant_no_actions"),
        _row(exit_reason="max_rounds_exhausted"),
        _row(exit_reason="context_length_exceeded"),
        {"question": "no agent meta"},
    ]
    metrics = aggregate_agent_trajectory_distribution(rows)
    assert metrics["agent_trajectory_n_questions"] == 4.0
    assert metrics["agent_trajectory_agent_answer_count"] == 1.0
    assert metrics["agent_trajectory_format_error_count"] == 1.0
    assert metrics["agent_trajectory_max_turns_fallback_count"] == 1.0
    assert metrics["agent_trajectory_other_count"] == 1.0
    assert metrics["agent_trajectory_agent_answer_rate"] == 0.25
    assert metrics["agent_trajectory_format_error_rate"] == 0.25
    assert metrics["agent_trajectory_max_turns_fallback_rate"] == 0.25
    assert metrics["agent_trajectory_other_rate"] == 0.25

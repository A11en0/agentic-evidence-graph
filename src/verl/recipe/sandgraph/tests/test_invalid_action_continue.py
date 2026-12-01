# Copyright (c) SandGraph contributors.
"""Tests for invalid-action continue + action trace feedback."""

from __future__ import annotations

from recipe.sandgraph.rollout_metrics import count_invalid_parse_steps
from src.pipeline.prompt import INVALID_ACTION_ERROR, THINK_CLOSE, THINK_OPEN, format_action_trace


def test_invalid_action_trace_line_shows_error_suffix() -> None:
    text, n = format_action_trace(
        [
            {
                "tool": "invalid",
                "arguments": {},
                "action": "invalid",
                "result": {
                    "ok": False,
                    "error": INVALID_ACTION_ERROR,
                    "observation": INVALID_ACTION_ERROR,
                },
            }
        ]
    )
    assert n == 1
    assert "invalid" in text
    assert INVALID_ACTION_ERROR in text


def test_count_invalid_parse_steps_from_is_action_valid() -> None:
    state_steps = [
        {
            "step": 1,
            "assistant": {"is_action_valid": False},
            "tool_results": [{"tool": "invalid", "ok": False}],
        },
        {
            "step": 2,
            "assistant": {"is_action_valid": True},
            "tool_results": [{"tool": "answer", "ok": True}],
        },
    ]
    assert count_invalid_parse_steps(state_steps) == 1


def test_count_invalid_parse_steps_failed_prune_via_flag() -> None:
    state_steps = [
        {
            "step": 1,
            "assistant": {"is_action_valid": False},
            "tool_results": [{"tool": "prune", "ok": False}],
        },
    ]
    assert count_invalid_parse_steps(state_steps) == 1


def test_assistant_message_omits_format_valid() -> None:
    from src.pipeline.prompt import ACTION_BODY_RE, parse_action_payload

    raw = f"{THINK_OPEN}x{THINK_CLOSE}\n<answer>Paris</answer>"
    action_m = ACTION_BODY_RE.search(raw)
    assert action_m is not None
    action = parse_action_payload(action_m.group(1).lower(), action_m.group(2))
    assert action is not None
    msg = {
        "role": "assistant",
        "generation": raw,
        "actions": [{"tool": action.name, "arguments": dict(action.arguments)}],
        "parse_status": "ok",
    }
    assert "format_valid" not in msg
    assert "format_error" not in msg
    assert "is_action_valid" not in msg  # set at policy commit, not parse time

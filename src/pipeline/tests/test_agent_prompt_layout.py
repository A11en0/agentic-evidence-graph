"""Prompt layout for the step-independent agent user message."""

from __future__ import annotations

from src.pipeline.prompt import TAG_AGENT_STEP_INSTRUCTION, build_agent_messages


def test_build_agent_messages_order() -> None:
    user = build_agent_messages(
        "Who directed Inception?",
        action_trace="Step 1: <expand> Who directed Inception? </expand> <result> added `p_1` </result>",
        graph_state="# Graph State (1 passages)\n\n## Passages\n`p_1` (Title: Inception) ...\n",
        step_count=1,
        last_tool="expand",
    )[0]["content"]
    assert user.index(TAG_AGENT_STEP_INSTRUCTION) < user.index("Your question:")
    assert user.index("Your question:") < user.index("Your current graph observation is:")
    assert user.index("# Graph State") < user.index("# Action History")
    assert "Who directed Inception?" in user


def test_empty_history_omits_action_history_block() -> None:
    user = build_agent_messages(
        "Who directed Inception?",
        action_trace="",
        graph_state="",
    )[0]["content"]
    assert "# Action History" not in user
    assert "Graph is empty" in user

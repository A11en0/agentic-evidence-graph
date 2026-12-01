"""Passive prune must tokenize with the same chat-template kwargs as rollout."""

from __future__ import annotations

from typing import Any

from src.common.prompt_budget import get_prompt_ids


class _RecordingTok:
    """Minimal tokenizer that records apply_chat_template kwargs."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(dict(kwargs))
        enable_thinking = kwargs.get("enable_thinking", True)
        # Mimic Qwen3: enable_thinking=False adds 4 empty-think tokens.
        n = 10 + (0 if enable_thinking else 4)
        return list(range(n))


def test_get_prompt_ids_forwards_enable_thinking() -> None:
    tok = _RecordingTok()
    ids = get_prompt_ids(tok, [{"role": "user", "content": "hi"}], enable_thinking=False)
    assert len(ids) == 14
    assert tok.calls[-1].get("enable_thinking") is False


def test_nested_apply_chat_template_kwargs_does_not_forward_thinking() -> None:
    """Regression: graph_env used to pass apply_chat_template_kwargs=dict (nested)."""
    tok = _RecordingTok()
    ids = get_prompt_ids(
        tok,
        [{"role": "user", "content": "hi"}],
        max_prompt_length=None,
        apply_chat_template_kwargs={"enable_thinking": False},
    )
    # Nested dict is not enable_thinking=False → undercount (Qwen3-style).
    assert len(ids) == 10
    assert "enable_thinking" not in tok.calls[-1]

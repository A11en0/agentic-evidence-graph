# Copyright (c) SandGraph contributors.
"""Unified prompt-token budget helpers (aligned with Search-R1 ``max_prompt_length``).

Token counting uses the same HF tokenizer encode path as
``RollingPromptSession`` / Search-R1 training eval. Overflow policies are
method-specific and live in each baseline; this module only provides shared
primitives.
"""

from __future__ import annotations

from typing import Any

# Match Search-R1 ``data.max_prompt_length=4096`` for fair agentic comparison.
DEFAULT_MAX_PROMPT_LENGTH = 4096


def tokenizer_of(llm: Any) -> Any | None:
    return getattr(llm, "tokenizer", None)


def count_tokens(tokenizer: Any | None, text: str) -> int:
    """Count tokens for a raw string (no chat template)."""
    raw = text or ""
    if tokenizer is None:
        # Conservative fallback when tokenizer is unavailable (~Qwen-ish).
        return max(1, (len(raw) + 2) // 3)
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        return len(encode(raw, add_special_tokens=False))
    out = tokenizer(raw, add_special_tokens=False)
    if isinstance(out, dict):
        return len(out["input_ids"])
    return len(out)


def apply_chat_template(
    tokenizer: Any | None,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """String chat template; falls back to joined contents without a tokenizer."""
    if tokenizer is None:
        parts: list[str] = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content") or "")
            parts.append(f"{role}: {content}")
        return "\n".join(parts)
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        text = tokenizer.apply_chat_template(
            messages,
            enable_thinking=enable_thinking,
            **kwargs,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(text, str):
        raise TypeError(f"apply_chat_template returned {type(text)!r}")
    return text


def count_chat_tokens(
    tokenizer: Any | None,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> int:
    """Count tokens as the chat / completions API will see them."""
    return count_tokens(
        tokenizer,
        apply_chat_template(
            tokenizer,
            messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        ),
    )


def normalize_token_ids(tokenized_output: Any) -> list[int]:
    """Normalize ``apply_chat_template(tokenize=True)`` output into ``list[int]``."""
    token_ids = tokenized_output
    if isinstance(tokenized_output, dict):
        if "input_ids" in tokenized_output:
            token_ids = tokenized_output["input_ids"]
    elif hasattr(tokenized_output, "input_ids"):
        token_ids = tokenized_output.input_ids

    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if isinstance(token_ids, tuple):
        token_ids = list(token_ids)
    if isinstance(token_ids, list) and len(token_ids) == 1 and isinstance(token_ids[0], (list, tuple)):
        token_ids = list(token_ids[0])
    if not isinstance(token_ids, list):
        raise TypeError(
            f"token_ids must be list-like token ids, got {type(token_ids).__name__}: {token_ids!r}"
        )

    normalized: list[int] = []
    for token_id in token_ids:
        if hasattr(token_id, "item"):
            token_id = token_id.item()
        normalized.append(int(token_id))
    return normalized


def get_prompt_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    **apply_chat_template_kwargs: Any,
) -> list[int]:
    """Tokenize chat ``messages`` for a generation prompt (shared by env fit + rollout)."""
    msgs = list(messages or [])
    kwargs = dict(apply_chat_template_kwargs)
    try:
        ids = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        return normalize_token_ids(ids)
    except Exception:
        # Templates that require at least one user message (e.g. Qwen3.5).
        dummy = [{"role": "user", "content": [{"type": "text", "text": ""}]}]
        prefix = tokenizer.apply_chat_template(
            dummy,
            tokenize=True,
            add_generation_prompt=False,
            **kwargs,
        )
        output = tokenizer.apply_chat_template(
            dummy + msgs,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        prefix_ids = normalize_token_ids(prefix)
        full_ids = normalize_token_ids(output)
        return full_ids[len(prefix_ids) :]


def left_truncate_text(
    tokenizer: Any | None,
    text: str,
    *,
    max_tokens: int,
) -> str:
    """Keep the **rightmost** ``max_tokens`` (Search-R1 / RollingPromptSession)."""
    if max_tokens is None or int(max_tokens) <= 0:
        return text
    cap = int(max_tokens)
    raw = text or ""
    if tokenizer is None:
        # Char proxy matching count_tokens fallback.
        max_chars = cap * 3
        return raw if len(raw) <= max_chars else raw[-max_chars:]
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        ids = list(encode(raw, add_special_tokens=False))
    else:
        out = tokenizer(raw, add_special_tokens=False)
        ids = list(out["input_ids"] if isinstance(out, dict) else out)
    if len(ids) <= cap:
        return raw
    return tokenizer.decode(ids[-cap:], skip_special_tokens=False)


def fit_chat_messages_left_truncate(
    tokenizer: Any | None,
    messages: list[dict[str, Any]],
    *,
    max_prompt_length: int,
    enable_thinking: bool = False,
) -> list[dict[str, Any]]:
    """If templated messages exceed budget, left-truncate the last user content.

    Used by single-turn / per-round methods (e.g. Iter-RetGen) that have no
    demo-drop policy: keep the question tail, drop leading passages.
    """
    if max_prompt_length is None or int(max_prompt_length) <= 0:
        return messages
    cap = int(max_prompt_length)
    if count_chat_tokens(tokenizer, messages, enable_thinking=enable_thinking) <= cap:
        return messages

    msgs = [dict(m) for m in messages]
    # Prefer truncating the last user message body.
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") != "user":
            continue
        body = str(msgs[i].get("content") or "")
        # Binary-search char cut is fragile; iteratively left-truncate body tokens
        # until the full chat template fits.
        body_ids_len = count_tokens(tokenizer, body)
        # Reserve a small template overhead estimate via probing.
        lo, hi = 0, body_ids_len
        best = body
        while lo <= hi:
            mid = (lo + hi) // 2
            truncated = left_truncate_text(tokenizer, body, max_tokens=mid)
            trial = [dict(m) for m in msgs]
            trial[i] = {**trial[i], "content": truncated}
            n = count_chat_tokens(tokenizer, trial, enable_thinking=enable_thinking)
            if n <= cap:
                best = truncated
                lo = mid + 1
            else:
                hi = mid - 1
        msgs[i] = {**msgs[i], "content": best}
        return msgs
    return msgs

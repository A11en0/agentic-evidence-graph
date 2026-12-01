# Copyright (c) SandGraph contributors.
"""Episode-level trajectory token occupancy (the sequence that hits the architecture cap).

Packed recipes (Search-R1, AutoRefine, Graph-R1, IGPO, EvoGraph) store the growing
transcript in the TQ **response** field (cap ≈ 4096). Per-step recipes (SandGraph,
GiGPO) grow a rolling **prompt** (cap ≈ 4096) and write one TQ row per policy step;
after session dedupe the last row is the end-of-episode window.

Call this on **deduped** episode records so each trajectory contributes once.
"""

from __future__ import annotations

from typing import Any


def _as_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _record_length_fields(record: dict[str, Any]) -> tuple[float | None, float | None, float | None, float | None]:
    tags = record.get("tags") if isinstance(record.get("tags"), dict) else {}
    extra = record.get("extra_fields") if isinstance(record.get("extra_fields"), dict) else {}
    diag = extra.get("search_r1_mask_diagnostics") or extra.get("sandgraph_mask_diagnostics") or {}
    if not isinstance(diag, dict):
        diag = {}

    prompt_len = _as_float(tags.get("prompt_len"))
    response_len = _as_float(tags.get("response_len"))
    if prompt_len is None:
        prompt_len = _as_float(diag.get("prompt_len"))
    if response_len is None:
        response_len = _as_float(diag.get("response_len"))

    prompt_cap = _as_float(tags.get("prompt_cap"))
    response_cap = _as_float(tags.get("response_cap"))
    return prompt_len, response_len, prompt_cap, response_cap


def is_packed_trajectory(*, prompt_cap: float | None, response_cap: float | None) -> bool:
    """True when the growing transcript lives in the TQ response field."""
    if prompt_cap is None or response_cap is None:
        return False
    return response_cap >= prompt_cap > 0


def traj_tokens_for_record(record: dict[str, Any]) -> tuple[float, bool] | None:
    """Return ``(traj_tokens, clipped)`` for one deduped episode record."""
    prompt_len, response_len, prompt_cap, response_cap = _record_length_fields(record)
    if prompt_len is None and response_len is None:
        return None

    packed = is_packed_trajectory(prompt_cap=prompt_cap, response_cap=response_cap)
    if packed:
        tokens = float(response_len or 0.0)
        cap = min(prompt_cap, response_cap) if prompt_cap and response_cap else None
        clipped = bool(cap is not None and tokens >= cap)
        return tokens, clipped

    # Per-step: last-row prompt+response is the rolling window at episode end.
    prompt = float(prompt_len or 0.0)
    response = float(response_len or 0.0)
    tokens = prompt + response
    clipped = bool(prompt_cap is not None and prompt_cap > 0 and prompt >= prompt_cap)
    return tokens, clipped


def aggregate_traj_token_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """``rollout/traj_tokens/{mean,max,clip_ratio}`` over deduped episode records."""
    values: list[float] = []
    clips: list[float] = []
    for record in records:
        parsed = traj_tokens_for_record(record)
        if parsed is None:
            continue
        tokens, clipped = parsed
        values.append(tokens)
        clips.append(1.0 if clipped else 0.0)
    if not values:
        return {}
    return {
        "rollout/traj_tokens/mean": sum(values) / len(values),
        "rollout/traj_tokens/max": float(max(values)),
        "rollout/traj_tokens/clip_ratio": sum(clips) / len(clips),
    }

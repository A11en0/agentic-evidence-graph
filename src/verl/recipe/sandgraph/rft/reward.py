# Copyright (c) SandGraph contributors.
"""GRPO reward wrapper that also dumps SIO state steps for RFT export.

``val_only`` jsonl only keeps ``reward_extra_info``. Attach compact
``rft_state_steps`` so ``export_rft_parquet.py`` can rebuild per-step SFT
messages. Numeric val metrics skip non-scalar fields.
"""

from __future__ import annotations

from typing import Any

from recipe.sandgraph.outcome_reward import compute_score as _compute_score


def _compact_state_steps(steps: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(steps, list):
        return out
    for step in steps:
        if not isinstance(step, dict):
            continue
        row = dict(step)
        row.pop("state_observation", None)
        out.append(row)
    return out


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | list[str],
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    extra = dict(extra_info or {})
    payload = _compute_score(
        data_source,
        solution_str,
        ground_truth,
        extra_info=extra,
        **kwargs,
    )
    nested = extra.get("sandgraph_extra_info")
    nested = nested if isinstance(nested, dict) else {}
    payload["rft_state_steps"] = _compact_state_steps(extra.get("sandgraph_state_steps"))
    payload["rft_trajectory"] = list(extra.get("sandgraph_trajectory") or [])
    payload["rft_question"] = str(extra.get("sandgraph_question") or nested.get("question") or extra.get("question") or "")
    payload["rft_dataset"] = str(extra.get("sandgraph_corpus_dataset") or nested.get("dataset") or extra.get("dataset") or "")
    payload["rft_question_id"] = str(nested.get("question_id") or extra.get("question_id") or "")
    payload["rft_index"] = extra.get("index")
    payload["rft_uid"] = extra.get("uid")
    payload["rft_session_id"] = extra.get("session_id")
    return payload

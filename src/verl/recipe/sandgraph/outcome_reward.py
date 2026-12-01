# Copyright (c) SandGraph contributors.
"""Outcome reward for SandGraph GRPO (answer + optional tool-use shaping).

Knobs come from ``recipe.sandgraph`` via ``apply_sandgraph_recipe`` (see ``config.py``).
"""

from __future__ import annotations

import os
from typing import Any

from recipe.sandgraph.config import SandgraphConfig
from recipe.sandgraph.rollout_metrics import (
    trajectory_has_effective_prune,
    trajectory_has_gated_verify,
)

# Populated by apply_sandgraph_recipe; defaults from SandgraphConfig.
_DEFAULTS = SandgraphConfig()
ANSWER_REWARD_COEF = float(_DEFAULTS.answer_reward_coef)
F1_SHAPING_COEF = float(getattr(_DEFAULTS, "f1_shaping_coef", 0.0))
FORMAT_REWARD_COEF = float(_DEFAULTS.format_reward_coef)
PRUNE_TOOL_BONUS = float(_DEFAULTS.prune_tool_bonus)
EARLY_STOP_PRUNE_PARITY = bool(getattr(_DEFAULTS, "early_stop_prune_parity", False))
VERIFY_TOOL_BONUS = float(_DEFAULTS.verify_tool_bonus)
# AutoRefine-style retrieval bonus: cover-EM on union of policy reasonings.
REFINE_REWARD_COEF = float(_DEFAULTS.refine_reward_coef)
ANSWER_METRIC = str(_DEFAULTS.answer_metric)
TURN_PENALTY = float(getattr(_DEFAULTS, "turn_penalty", 0.0))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _extract_pred_answer(extra_info: dict[str, Any]) -> str:
    """Only accept predictions produced by a successful ``answer`` tool call."""
    if not extra_info.get("sandgraph_terminal"):
        return ""
    val = extra_info.get("pred_answer")
    return val.strip() if isinstance(val, str) and val.strip() else ""


def _structure_eligible(extra_info: dict[str, Any]) -> bool:
    """Trajectory ended with a successful ``answer`` tool (Search-R1 aligned; no format re-check)."""
    return extra_info.get("loop_exit_reason") == "answer" and bool(extra_info.get("sandgraph_terminal"))


def _score_em(pred: str, ground_truth: str | list[str]) -> float:
    from src.eval.metrics.search_r1_em import em_check

    if not pred.strip():
        return 0.0
    return float(em_check(pred, ground_truth))


def _score_token_f1(pred: str, ground_truth: str | list[str]) -> float:
    from src.eval.metrics.search_r1_em import compute_answer_f1

    if not pred.strip():
        return 0.0
    return float(compute_answer_f1(pred, ground_truth))


def _answer_score(pred: str, ground_truth: str | list[str]) -> float:
    if ANSWER_METRIC == "token-f1":
        return _score_token_f1(pred, ground_truth)
    return _score_em(pred, ground_truth)


def _thinking_from_assistant(assistant: dict[str, Any]) -> str:
    thinking = assistant.get("thinking")
    if isinstance(thinking, str) and thinking.strip():
        return thinking.strip()
    generation = assistant.get("generation")
    if isinstance(generation, str) and generation.strip():
        from src.pipeline.prompt import THINK_BODY_RE

        m = THINK_BODY_RE.search(generation)
        return m.group(1).strip() if m else ""
    return ""


def _thinking_from_traj_step(step: dict[str, Any]) -> str:
    thinking = step.get("thinking")
    if isinstance(thinking, str) and thinking.strip():
        return thinking.strip()
    generation = step.get("generation")
    if isinstance(generation, str) and generation.strip():
        from src.pipeline.prompt import THINK_BODY_RE

        m = THINK_BODY_RE.search(generation)
        return m.group(1).strip() if m else ""
    return ""


def _all_policy_reasoning(extra_info: dict[str, Any]) -> str:
    """Join all policy-turn reasonings (AutoRefine: concat all ``<refine>`` blocks).

    Skips ``verify`` tool turns: that CoT is sufficiency meta-judgment, not knowledge
    distillation. ``state_steps`` only store policy assistants (not verify-subcall text).
    """
    parts: list[str] = []
    for step in extra_info.get("sandgraph_state_steps") or []:
        if not isinstance(step, dict):
            continue
        tools = [
            str(tr.get("tool") or "")
            for tr in (step.get("tool_results") or [])
            if isinstance(tr, dict)
        ]
        if tools and all(t == "verify" for t in tools):
            continue
        assistant = step.get("assistant")
        if isinstance(assistant, dict):
            text = _thinking_from_assistant(assistant)
            if text:
                parts.append(text)
    if parts:
        return " ".join(parts)

    for step in extra_info.get("sandgraph_trajectory") or []:
        if not isinstance(step, dict):
            continue
        if str(step.get("tool_call") or "") == "verify":
            continue
        text = _thinking_from_traj_step(step)
        if text:
            parts.append(text)
    return " ".join(parts)


def _cover_em_reasoning(reasoning: str, ground_truth: str | list[str]) -> float:
    """AutoRefine cover-EM / subEM: normalized gold is a substring of reasoning."""
    if not reasoning.strip():
        return 0.0
    from src.eval.metrics.search_r1_em import subem_check

    return float(subem_check(reasoning, ground_truth))


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | list[str],
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, float]:
    del data_source, solution_str, kwargs
    extra_info = dict(extra_info or {})
    structure_eligible = _structure_eligible(extra_info)
    pred = _extract_pred_answer(extra_info)
    em = _score_em(pred, ground_truth) if structure_eligible else 0.0
    f1 = _score_token_f1(pred, ground_truth) if structure_eligible else 0.0
    answer_score = _answer_score(pred, ground_truth) if structure_eligible else 0.0

    # AutoRefine R_Ret: cover-EM on union of policy reasonings (exclude verify).
    reasoning = _all_policy_reasoning(extra_info) if structure_eligible else ""
    refine_hit = _cover_em_reasoning(reasoning, ground_truth) > 0.0 if structure_eligible else False
    turns = len(extra_info.get("sandgraph_state_steps") or extra_info.get("sandgraph_trajectory") or [])

    if not structure_eligible:
        answer_reward = format_reward = refine_reward = 0.0
        prune_tool_bonus = verify_tool_bonus = 0.0
    else:
        shaped_answer = answer_score
        if F1_SHAPING_COEF > 0.0 and em < 1.0 and f1 > 0.0:
            shaped_answer = answer_score + float(F1_SHAPING_COEF) * (1.0 - float(em)) * float(f1)
        answer_reward = ANSWER_REWARD_COEF * _clamp01(shaped_answer)
        # AutoRefine: refine bonus only when exact match / base answer_score == 0.
        refine_reward = 0.0
        if answer_score <= 0.0 and refine_hit and REFINE_REWARD_COEF > 0.0:
            refine_reward = float(REFINE_REWARD_COEF)
        answer_wrong = answer_score < 1.0
        format_reward = FORMAT_REWARD_COEF if answer_wrong and FORMAT_REWARD_COEF > 0.0 else 0.0
        prune_tool_bonus = 0.0
        verify_tool_bonus = 0.0
        if answer_score >= 1.0:
            if PRUNE_TOOL_BONUS > 0.0 and (
                trajectory_has_effective_prune(extra_info)
                or (EARLY_STOP_PRUNE_PARITY and turns > 0)
            ):
                prune_tool_bonus = PRUNE_TOOL_BONUS
            if VERIFY_TOOL_BONUS > 0.0 and trajectory_has_gated_verify(extra_info):
                verify_tool_bonus = VERIFY_TOOL_BONUS

    active_turn_penalty = TURN_PENALTY
    _env_turn_pen = os.getenv("SANDGRAPH_TURN_PENALTY", "").strip()
    if _env_turn_pen:
        try:
            active_turn_penalty = float(_env_turn_pen)
        except ValueError:
            pass

    turn_penalty_cost = float(active_turn_penalty) * float(turns) if active_turn_penalty > 0.0 else 0.0
    score = answer_reward + format_reward + refine_reward + prune_tool_bonus + verify_tool_bonus - turn_penalty_cost

    return {
        "score": score,
        # ``acc`` selects val-core (logged as ``em``); keep ``em`` for dumps / rollout metrics.
        "acc": float(em),
        "em": em,
        "f1": f1,
        "answer_metric": ANSWER_METRIC,
        "answer_score": answer_score,
        "pred_answer": pred,
        "structure_format": float(structure_eligible),
        "answer_reward": answer_reward,
        "format_reward": format_reward,
        "refine_reward": float(refine_reward),
        "prune_tool_bonus": prune_tool_bonus,
        "verify_tool_bonus": verify_tool_bonus,
        "turn_penalty": turn_penalty_cost,
        "turns": float(turns),
        "loop_exit_reason": str(extra_info.get("loop_exit_reason", "")),
    }

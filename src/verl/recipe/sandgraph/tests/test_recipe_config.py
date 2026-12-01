# Copyright (c) SandGraph contributors.
"""Tests for recipe.sandgraph Hydra knobs."""

from __future__ import annotations

import pytest

from recipe.sandgraph import outcome_reward as reward_mod
from recipe.sandgraph.config import (
    apply_sandgraph_recipe,
    get_sandgraph_config,
    resolve_sandgraph_config,
    resolve_sandgraph_recipe,
)


def test_resolve_defaults():
    cfg = resolve_sandgraph_config()
    assert cfg.answer_metric == "em"
    assert cfg.phi_tau == 0.4
    assert cfg.ppr_k == 3
    assert cfg.retrieve_topk == 5
    as_dict = resolve_sandgraph_recipe()
    assert as_dict["retrieve_topk"] == 5


def test_apply_overrides_modules(monkeypatch=None):
    cfg = apply_sandgraph_recipe(
        overrides={
            "answer_reward_coef": 0.5,
            "format_reward_coef": 0.2,
            "phi_tau": 0.25,
            "gigpo_gamma": 0.9,
            "invalid_action_penalty_coef": 0.02,
            "ppr_k": 5,
            "retrieve_topk": 7,
        }
    )
    assert cfg.retrieve_topk == 7
    active = get_sandgraph_config()
    assert active.retrieve_topk == 7
    assert reward_mod.ANSWER_REWARD_COEF == 0.5
    assert reward_mod.FORMAT_REWARD_COEF == 0.2
    assert active.phi_tau == 0.25
    assert active.gigpo_gamma == 0.9
    assert active.ppr_k == 5
    assert active.invalid_action_penalty_coef == 0.02
    # restore defaults for other tests in the same process
    apply_sandgraph_recipe()


@pytest.mark.parametrize("env_penalty, expected", [(None, .04), ("", .04), (" ", .04), ("0", 0), ("0.03", .06)])
def test_turn_penalty_config_sync_and_explicit_environment_override(monkeypatch, env_penalty, expected):
    monkeypatch.setenv("TURN_PENALTY", "0.9")  # launcher input must not override resolved Hydra config
    if env_penalty is None:
        monkeypatch.delenv("SANDGRAPH_TURN_PENALTY", raising=False)
    else:
        monkeypatch.setenv("SANDGRAPH_TURN_PENALTY", env_penalty)
    try:
        cfg = apply_sandgraph_recipe(overrides={"turn_penalty": "0.02", "early_stop_prune_parity": False}, log=False)
        assert cfg.turn_penalty == reward_mod.TURN_PENALTY == .02
        assert reward_mod.EARLY_STOP_PRUNE_PARITY is False
        result = reward_mod.compute_score("", "", "Paris", {
            "sandgraph_state_steps": [{"step": 1}, {"step": 2}],
        })
        assert result["turn_penalty"] == pytest.approx(expected)
    finally:
        apply_sandgraph_recipe(log=False)


def test_default_early_answer_has_prune_parity_bonus():
    try:
        cfg = apply_sandgraph_recipe(log=False)
        assert cfg.early_stop_prune_parity is True
        result = reward_mod.compute_score("", "", "Paris", {
            "sandgraph_terminal": True, "loop_exit_reason": "answer", "pred_answer": "Paris",
            "sandgraph_state_steps": [{"step": 1, "tool_results": [{"tool": "answer", "ok": True}]}],
        })
        assert result["prune_tool_bonus"] == cfg.prune_tool_bonus
    finally:
        apply_sandgraph_recipe(log=False)

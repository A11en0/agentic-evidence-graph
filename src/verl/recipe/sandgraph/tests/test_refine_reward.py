"""AutoRefine-style refine reward: cover-EM on union of policy reasonings (excl. verify)."""

from __future__ import annotations

import recipe.sandgraph.outcome_reward as reward


def _eligible_extra(*traj_steps: dict) -> dict:
    return {
        "sandgraph_terminal": True,
        "loop_exit_reason": "answer",
        "pred_answer": "wrong",
        "sandgraph_trajectory": list(traj_steps),
    }


def _set_knobs(*, refine: float = 0.1, format_coef: float = 0.0) -> None:
    reward.ANSWER_METRIC = "em"
    reward.ANSWER_REWARD_COEF = 1.0
    reward.REFINE_REWARD_COEF = refine
    reward.FORMAT_REWARD_COEF = format_coef
    reward.PRUNE_TOOL_BONUS = 0.0
    reward.VERIFY_TOOL_BONUS = 0.0


def test_refine_bonus_when_gold_in_any_policy_reasoning() -> None:
    _set_knobs(refine=0.1, format_coef=0.1)
    out = reward.compute_score(
        "x",
        "",
        ["Paris"],
        extra_info=_eligible_extra(
            {
                "tool_call": "expand",
                "arguments": {"query": "q1"},
                "thinking": "Evidence mentions Paris.",
            },
            {
                "tool_call": "answer",
                "arguments": {"text": "wrong"},
                "thinking": "Still unsure.",
                "ok": True,
            },
        ),
    )
    assert float(out["answer_score"]) == 0.0
    assert abs(float(out["refine_reward"]) - 0.1) < 1e-9
    # format (0.1) + refine (0.1)
    assert abs(float(out["score"]) - 0.2) < 1e-9
    assert "refine_subem" not in out


def test_refine_ignores_verify_only_reasoning() -> None:
    _set_knobs(refine=0.1, format_coef=0.0)
    out = reward.compute_score(
        "x",
        "",
        ["Paris"],
        extra_info=_eligible_extra(
            {
                "tool_call": "verify",
                "thinking": "Evidence is enough because Paris is the capital.",
                "status": "sufficient",
            },
            {
                "tool_call": "answer",
                "arguments": {"text": "wrong"},
                "thinking": "Guessing.",
                "ok": True,
            },
        ),
    )
    assert float(out["refine_reward"]) == 0.0


def test_no_refine_bonus_when_answer_correct() -> None:
    _set_knobs(refine=0.1, format_coef=0.0)
    out = reward.compute_score(
        "x",
        "",
        ["Paris"],
        extra_info={
            "sandgraph_terminal": True,
            "loop_exit_reason": "answer",
            "pred_answer": "Paris",
            "sandgraph_trajectory": [
                {
                    "tool_call": "answer",
                    "arguments": {"text": "Paris"},
                    "thinking": "Answer is Paris.",
                    "ok": True,
                }
            ],
        },
    )
    assert float(out["answer_score"]) == 1.0
    assert float(out["refine_reward"]) == 0.0


if __name__ == "__main__":
    test_refine_bonus_when_gold_in_any_policy_reasoning()
    test_refine_ignores_verify_only_reasoning()
    test_no_refine_bonus_when_answer_correct()
    print("ok")

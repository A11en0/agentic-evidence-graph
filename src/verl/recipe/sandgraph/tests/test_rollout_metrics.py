# Copyright (c) SandGraph contributors.

from __future__ import annotations

import pytest

from recipe.sandgraph.rollout_metrics import (
    aggregate_process_reward_metrics,
    aggregate_rollout_batch_metrics,
    count_passive_prune_steps,
)


def _record(
    uid: str,
    pred: str,
    gold: str,
    acc: float,
    score: float,
    structure_format: float = 1.0,
    format_reward: float = 0.0,
    answer_recall_reward: float = 0.0,
    state_steps: list | None = None,
    trajectory: list | None = None,
    sandgraph_policy_step: int | None = None,
    step_advantage: float | None = None,
    key_suffix: str = "0_0_0",
    data_source: str | None = None,
) -> dict:
    reward_extra = {
        "em": acc,
        "score": score,
        "structure_format": structure_format,
        "format_reward": format_reward,
        "answer_recall_reward": answer_recall_reward,
        "pred_answer": pred,
    }
    extra_fields: dict = {
        "pred_answer": pred,
        "sandgraph_terminal": bool(pred),
        "loop_exit_reason": "answer" if pred else "no_actions",
        "reward_extra_info": reward_extra,
    }
    if state_steps is not None:
        extra_fields["sandgraph_state_steps"] = state_steps
    if trajectory is not None:
        extra_fields["sandgraph_trajectory"] = trajectory
    if sandgraph_policy_step is not None:
        extra_fields["sandgraph_policy_step"] = sandgraph_policy_step
    if step_advantage is not None:
        extra_fields["step_advantage"] = step_advantage
    record = {
        "key": f"{uid}_{key_suffix}",
        "uid": uid,
        "gts": gold,
        "score": score,
        "extra_fields": extra_fields,
    }
    if data_source is not None:
        record["data_source"] = data_source
    return record


def test_aggregate_rollout_batch_metrics_logs_em_separate_from_reward():
    records = [
        _record(uid="uid_a", pred="Paris", gold="Paris", acc=1.0, score=1.0),
        _record(
            uid="uid_b",
            pred="London",
            gold="Paris",
            acc=0.0,
            score=0.3,
            format_reward=0.1,
            answer_recall_reward=0.2,
        ),
        _record(uid="uid_c", pred="", gold="Paris", acc=0.0, score=0.0, structure_format=0.0),
    ]
    metrics = aggregate_rollout_batch_metrics(records)

    assert metrics["rollout/em/mean"] == 1 / 3
    assert metrics["rollout/em/unknown/mean"] == 1 / 3
    assert metrics["rollout/n/unknown"] == 3.0
    assert metrics["rollout/reward/mean"] == (1.0 + 0.3 + 0.0) / 3
    assert metrics["rollout/format_reward/mean"] == 0.1 / 3
    assert metrics["rollout/process/traj_with_process_frac"] == 0.0
    assert metrics["rollout/process/step_count"] == 0.0


def test_aggregate_rollout_batch_metrics_em_by_dataset():
    records = [
        _record(
            uid="h1",
            pred="A",
            gold="A",
            acc=1.0,
            score=1.0,
            data_source="sandgraph/hotpotqa",
        ),
        _record(
            uid="h2",
            pred="B",
            gold="A",
            acc=0.0,
            score=0.0,
            data_source="sandgraph/hotpotqa",
        ),
        _record(
            uid="m1",
            pred="C",
            gold="C",
            acc=1.0,
            score=1.0,
            data_source="sandgraph/musique",
        ),
        _record(
            uid="m2",
            pred="D",
            gold="C",
            acc=0.0,
            score=0.0,
            data_source="sandgraph/musique",
        ),
        _record(
            uid="m3",
            pred="E",
            gold="C",
            acc=0.0,
            score=0.0,
            data_source="sandgraph/musique",
        ),
    ]
    metrics = aggregate_rollout_batch_metrics(records)

    assert metrics["rollout/em/mean"] == 2 / 5
    assert metrics["rollout/em/hotpotqa/mean"] == 0.5
    assert metrics["rollout/n/hotpotqa"] == 2.0
    assert metrics["rollout/em/musique/mean"] == 1 / 3
    assert metrics["rollout/n/musique"] == 3.0


def test_count_and_aggregate_passive_prune() -> None:
    traj = [
        {"tool_call": "expand", "ok": True},
        {"tool_call": "prune", "ok": True, "passive": True},
        {"tool_call": "prune", "ok": True, "passive": True},
        {"tool_call": "prune", "ok": True},  # agent prune — not passive
        {"tool_call": "answer", "ok": True},
    ]
    assert count_passive_prune_steps(traj) == 2

    records = [
        _record(
            uid="u0",
            pred="A",
            gold="A",
            acc=1.0,
            score=1.0,
            trajectory=traj,
        ),
        _record(
            uid="u1",
            pred="B",
            gold="B",
            acc=1.0,
            score=1.0,
            trajectory=[{"tool_call": "answer", "ok": True}],
        ),
    ]
    metrics = aggregate_rollout_batch_metrics(records)
    assert metrics["rollout/action/passive_prune/mean"] == 1.0  # (2+0)/2
    assert metrics["rollout/action/passive_prune/frac"] == 0.5
    assert metrics["rollout/action/prune/mean"] == 0.5  # agent prune only on u0


def test_aggregate_process_reward_metrics_scopes_to_process_steps():
    expand_answer = [
        {"step": 1, "tool_results": [{"tool": "expand", "ok": True}]},
        {"step": 2, "tool_results": [{"tool": "answer", "ok": True}]},
    ]
    answer_only = [
        {"step": 1, "tool_results": [{"tool": "answer", "ok": True}]},
    ]
    records = [
        _record(
            uid="q1",
            pred="A",
            gold="A",
            acc=1.0,
            score=1.0,
            state_steps=expand_answer,
            sandgraph_policy_step=1,
            step_advantage=1.0,
            key_suffix="0_0_2",
        ),
        _record(
            uid="q1",
            pred="B",
            gold="A",
            acc=0.0,
            score=0.0,
            state_steps=expand_answer,
            sandgraph_policy_step=1,
            step_advantage=-1.0,
            key_suffix="1_0_2",
        ),
        _record(
            uid="q2",
            pred="C",
            gold="C",
            acc=1.0,
            score=1.0,
            state_steps=answer_only,
            sandgraph_policy_step=1,
            step_advantage=0.0,
            key_suffix="0_0_1",
        ),
    ]
    metrics = aggregate_rollout_batch_metrics(records)

    assert metrics["rollout/process/traj_with_process_frac"] == 2 / 3
    assert metrics["rollout/process/step_count"] == 2.0
    assert metrics["rollout/process/step_A_nonzero_frac"] == 1.0
    assert metrics["rollout/process/step_A_abs_mean"] == 1.0
    assert metrics["rollout/process/groups_with_nonzero_A_frac"] == 0.5  # q1 yes, q2 no

    identical = aggregate_process_reward_metrics(
        [
            _record(
                uid="q",
                pred="x",
                gold="x",
                acc=1.0,
                score=1.0,
                state_steps=expand_answer,
                sandgraph_policy_step=1,
                step_advantage=0.0,
                key_suffix="0_0_1",
            ),
            _record(
                uid="q",
                pred="y",
                gold="x",
                acc=0.0,
                score=0.0,
                state_steps=expand_answer,
                sandgraph_policy_step=1,
                step_advantage=0.0,
                key_suffix="1_0_1",
            ),
        ]
    )
    assert identical["rollout/process/step_A_nonzero_frac"] == 0.0
@pytest.mark.parametrize("source", ["sandgraph_trajectory", "sandgraph_state_steps"])
@pytest.mark.parametrize("flag", ["skipped_final_turn", "search_skipped_final_turn"])
def test_final_turn_skips_are_not_effective_actions(source, flag):
    from recipe.sandgraph.rollout_metrics import (
        _count_valid_action_steps, count_duplicate_search_steps, count_trajectory_actions,
        count_valid_search_steps, trajectory_has_effective_prune, trajectory_has_gated_verify,
    )

    events = [
        {"tool": "verify", "ok": True, "status": "insufficient", flag: True},
        {"tool": "expand", "ok": True, "new_passage_ids": ["p_1"], flag: True,
         "prune_result": {"ok": True, "removed_passage_ids": ["p_2"]}},
        {"tool": "prune", "ok": True, flag: True},
    ]
    trajectory = [{**event, "tool_call": event["tool"]} for event in events]
    states = [{"step": i + 1, "tool_results": [event]} for i, event in enumerate(events)]
    extra = {source: trajectory if source == "sandgraph_trajectory" else states}
    assert not trajectory_has_effective_prune(extra)
    assert not trajectory_has_gated_verify(extra)
    assert _count_valid_action_steps(states) == 0
    assert count_valid_search_steps(trajectory) == 0
    assert count_duplicate_search_steps(trajectory) == 0
    assert sum(count_trajectory_actions(trajectory).values()) == 0

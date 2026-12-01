# Copyright (c) SandGraph contributors.
from __future__ import annotations

from recipe.sandgraph.agent_loop_manager import PolicyTurnSegment, TrajectoryState
from recipe.sandgraph.rollout_persistence import _parse_key, dedupe_trajectory_records
from recipe.sandgraph.tq_writer import pad_binary_mask, pad_token_ids


def _make_traj() -> TrajectoryState:
    return TrajectoryState(
        uid="q1",
        session_id=0,
        raw_prompt=[{"role": "user", "content": "Who?"}],
        extra_info={"question": "Who?", "corpus_dataset": "hotpotqa"},
        global_steps=1,
        validate=False,
        index=0,
        reward_model={"style": "rule", "ground_truth": ["Alice"]},
        data_source="sandgraph/hotpotqa",
    )


def test_policy_turn_segment_appends_response_ids() -> None:
    segment = PolicyTurnSegment(policy_step=1, prompt_ids=[1, 2, 3])
    segment.append_assistant_tokens([10, 11])
    assert segment.response_ids == [10, 11]


def test_trajectory_begin_policy_turn_is_independent() -> None:
    traj = _make_traj()
    seg1 = traj.begin_policy_turn(
        prompt_ids=[100, 101],
        prompt_messages=[{"role": "system", "content": "sys"}],
    )
    seg2 = traj.begin_policy_turn(
        prompt_ids=[200, 201, 202],
        prompt_messages=[{"role": "system", "content": "sys2"}],
    )
    assert seg1.prompt_ids != seg2.prompt_ids
    assert seg1.policy_step == 1 and seg2.policy_step == 2
    assert traj.generation_request_id() == f"{traj.request_id}:t{traj.policy_step}"
    assert len(traj.turn_segments) == 2


def test_parse_key_supports_policy_step_suffix() -> None:
    parsed = _parse_key("abc-def_0_3_2")
    assert parsed == {
        "sample_uid": "abc-def",
        "session_id": 0,
        "turn_index": 3,
        "policy_step": 2,
        "segment_kind": "policy",
    }


def test_parse_key_verify_suffix() -> None:
    parsed = _parse_key("abc-def_0_3_2_verify")
    assert parsed["policy_step"] == 2
    assert parsed["segment_kind"] == "verify"
    assert parsed["sample_uid"] == "abc-def"


def test_begin_verify_turn_keeps_current_policy_segment() -> None:
    traj = _make_traj()
    policy = traj.begin_policy_turn(prompt_ids=[1, 2])
    verify = traj.begin_verify_turn(policy_step=policy.policy_step, prompt_ids=[9, 9])
    verify.append_assistant_tokens([7, 8])
    assert traj.current_segment is policy
    assert verify.segment_kind == "verify"
    assert verify.policy_step == policy.policy_step
    assert len(traj.turn_segments) == 2


def test_dedupe_prefers_policy_row_over_verify_same_step() -> None:
    records = [
        {
            "key": "uid_0_1_2",
            "uid": "uid",
            "extra_fields": {"sandgraph_policy_step": 2, "pred_answer": "policy"},
        },
        {
            "key": "uid_0_1_2_verify",
            "uid": "uid",
            "extra_fields": {"sandgraph_policy_step": 2, "pred_answer": "verify"},
        },
    ]
    deduped = dedupe_trajectory_records(records)
    assert len(deduped) == 1
    assert deduped[0]["extra_fields"]["pred_answer"] == "policy"


def test_pad_token_ids_empty_sequence() -> None:
    class _Tok:
        pad_token_id = 0
        eos_token_id = 2

    out = pad_token_ids(_Tok(), [], max_length=4, padding_side="left")
    assert out["input_ids"].shape == (1, 4)
    assert out["attention_mask"].sum().item() == 0


def test_pad_binary_mask() -> None:
    tensor = pad_binary_mask([1, 1, 0], max_length=5)
    assert tensor.shape == (1, 5)
    assert tensor.squeeze(0).tolist() == [1, 1, 0, 0, 0]


def test_dedupe_trajectory_records_keeps_last_policy_step() -> None:
    records = [
        {
            "key": "uid_0_1_1",
            "uid": "uid",
            "extra_fields": {"sandgraph_policy_step": 1, "pred_answer": "A"},
        },
        {
            "key": "uid_0_1_3",
            "uid": "uid",
            "extra_fields": {"sandgraph_policy_step": 3, "pred_answer": "B"},
        },
        {
            "key": "uid_0_1_2",
            "uid": "uid",
            "extra_fields": {"sandgraph_policy_step": 2, "pred_answer": "C"},
        },
    ]
    deduped = dedupe_trajectory_records(records)
    assert len(deduped) == 1
    assert deduped[0]["extra_fields"]["pred_answer"] == "B"

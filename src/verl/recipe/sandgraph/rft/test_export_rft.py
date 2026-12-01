# Copyright (c) SandGraph contributors.
from __future__ import annotations

from recipe.sandgraph.rft.export_rft_parquet import pick_one, reject_reason, sft_rows_from_traj


def _ok_traj(**overrides):
    traj = {
        "prompt_uid": "idx:1",
        "session_key": ("idx:1", 0),
        "question": "Who wrote X?",
        "dataset": "hotpotqa",
        "pred_answer": "Ada",
        "gold_answer": "Ada",
        "em": 1.0,
        "structure_ok": True,
        "trajectory": [{"tool_call": "prune", "ok": True, "passage_ids": ["p1"]}],
        "state_steps": [
            {
                "step": 0,
                "prompt_messages": [{"role": "user", "content": "Graph State\n..."}],
                "assistant": {
                    "role": "assistant",
                    "generation": '<reasoning>drop noise</reasoning>\n<prune>{"ids": ["p1"]}</prune>',
                    "is_action_valid": True,
                    "parse_status": "ok",
                },
                "tool_results": [{"tool": "prune", "ok": True}],
            },
            {
                "step": 1,
                "prompt_messages": [{"role": "user", "content": "Graph State\npruned"}],
                "assistant": {
                    "role": "assistant",
                    "generation": "<reasoning>answer</reasoning>\n<answer>Ada</answer>",
                    "is_action_valid": True,
                    "parse_status": "ok",
                },
                "tool_results": [{"tool": "answer", "ok": True}],
            },
        ],
    }
    traj.update(overrides)
    return traj


def test_accepts_em1_with_prune():
    assert reject_reason(_ok_traj()) is None


def test_rejects_without_em():
    assert reject_reason(_ok_traj(em=0.0)) == "em"


def test_rejects_without_prune():
    traj = _ok_traj(trajectory=[{"tool_call": "expand", "ok": True}])
    traj["state_steps"][0]["tool_results"] = [{"tool": "expand", "ok": True}]
    assert reject_reason(traj) == "no_prune"


def test_rejects_invalid_action():
    traj = _ok_traj()
    traj["state_steps"][0]["assistant"]["is_action_valid"] = False
    assert reject_reason(traj) == "invalid"


def test_sft_rows_are_sio_pairs():
    rows = sft_rows_from_traj(_ok_traj())
    assert len(rows) == 2
    assert rows[0]["messages"][0]["role"] == "user"
    assert rows[0]["messages"][-1]["role"] == "assistant"
    assert "<prune>" in rows[0]["messages"][-1]["content"]


def test_pick_one_is_median_length():
    short = _ok_traj(session_key=("idx:1", 0), state_steps=_ok_traj()["state_steps"][:1])
    short["trajectory"] = [{"tool_call": "prune", "ok": True}]
    long = _ok_traj(session_key=("idx:1", 1))
    long["state_steps"] = long["state_steps"] + long["state_steps"]
    chosen = pick_one([short, _ok_traj(session_key=("idx:1", 2)), long])
    assert chosen["session_key"][1] == 2

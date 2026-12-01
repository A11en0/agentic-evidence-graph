# Smoke tests for SandGraph GiGPO / GPGPO attach.

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput

from recipe.sandgraph.step_advantage import calculate_gigpo_step_advantages_for_prompt_group
from recipe.sandgraph.tests.fake_env import fake_env_from_trajectory


def _seg(uid: str, session: int, step: int, score: float) -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[1],
        response_ids=[2, 3],
        response_mask=[1, 1],
        num_turns=1,
        metrics={},
        reward_score=score,
        extra_fields={
            "uid": uid,
            "session_id": session,
            "index": 0,
            "sandgraph_policy_step": step,
            "is_action_valid": True,
            "sandgraph_question": "q?",
            "sandgraph_trajectory": [],
            "reward_extra_info": {"answer_reward": score},
            "sandgraph_state_steps": [],
        },
    )


def _traj(uid: str, session: int, score: float, ppr_hash: str) -> list[AgentLoopOutput]:
    segs = [
        _seg(uid=uid, session=session, step=1, score=score),
        _seg(uid=uid, session=session, step=2, score=score),
    ]
    state_steps = [
        {
            "step": 1,
            "tool_results": [{"tool": "expand", "ok": True}],
            "ppr_anchor_content_ids": [ppr_hash],
            "assistant": {"is_action_valid": True},
        },
        {
            "step": 2,
            "tool_results": [{"tool": "answer", "ok": True}],
            "ppr_anchor_content_ids": [ppr_hash],
            "assistant": {"is_action_valid": True},
        },
    ]
    for seg in segs:
        seg.extra_fields["sandgraph_state_steps"] = list(state_steps)
    return segs


_EXPAND_STEP = {
    "tool_call": "expand",
    "arguments": {"query": "q"},
    "ok": True,
    "new_passage_ids": ["p_1"],
    "retrieval_passage_texts": ["anchor text"],
    "retrieval_passage_embeddings": [[1.0, 0.0, 0.0]],
}


def test_attach_gigpo_separates_anchors() -> None:
    from recipe.sandgraph.config import apply_sandgraph_recipe

    apply_sandgraph_recipe(
        overrides={
            "gigpo_gamma": 1.0,
            "invalid_action_penalty_coef": 0.0,
            "step_advantage_scope": "anchor",
        },
        log=False,
    )
    try:
        ppr_hash = "hash:p_1"
        good = _traj(uid="u0", session=0, score=1.0, ppr_hash=ppr_hash)
        bad = _traj(uid="u0", session=1, score=0.0, ppr_hash=ppr_hash)
        for segs in (good, bad):
            for seg in segs:
                seg.extra_fields["sandgraph_trajectory"] = [_EXPAND_STEP]
        env = fake_env_from_trajectory([_EXPAND_STEP])
        calculate_gigpo_step_advantages_for_prompt_group(
            [good, bad], envs=[env, env], include_process_reward=False
        )
        assert good[1].extra_fields["step_advantage"] > 0
        assert bad[1].extra_fields["step_advantage"] < 0
        # γ=1 + sparse outcome → same R on expand and answer within a traj
        assert abs(good[0].extra_fields["step_advantage"] - good[1].extra_fields["step_advantage"]) < 1e-5
    finally:
        apply_sandgraph_recipe(log=False)


def test_gpgpo_adds_process_on_expand() -> None:
    """With process reward, expand path attaches step_advantage."""
    from recipe.sandgraph.config import apply_sandgraph_recipe

    apply_sandgraph_recipe(
        overrides={"phi_alpha": 1.0, "gigpo_gamma": 1.0, "invalid_action_penalty_coef": 0.0},
        log=False,
    )
    try:
        ppr_hash = "hash:p_1"
        traj = _traj(uid="u0", session=0, score=0.0, ppr_hash=ppr_hash)
        for seg in traj:
            seg.extra_fields["sandgraph_trajectory"] = [_EXPAND_STEP]
        env = fake_env_from_trajectory([_EXPAND_STEP])
        calculate_gigpo_step_advantages_for_prompt_group([traj], envs=[env], include_process_reward=True)
        assert "step_advantage" in traj[0].extra_fields
        re = traj[0].extra_fields["reward_extra_info"]
        assert "1" in re["step_advantages_by_policy_step"]
        assert "2" in re["step_advantages_by_policy_step"]
        assert set(re["step_rewards_by_policy_step"]) == {"1", "2"}
    finally:
        apply_sandgraph_recipe(log=False)


@pytest.mark.parametrize("scope", ["anchor", "info"])
@pytest.mark.parametrize("em", [0.0, 1.0])
def test_process_gate_survives_group_zscore(scope, em):
    from recipe.sandgraph.config import apply_sandgraph_recipe

    def run(gated):
        apply_sandgraph_recipe(overrides={
            "phi_outcome_gate": gated, "step_advantage_scope": scope, "gigpo_gamma": .95,
        }, log=False)
        groups, envs = [], []
        for session, vector in enumerate(([1., 0.], [.6, .8])):
            segments = [_seg("u0", session, ps, 0.0) for ps in (1, 2, 3)]
            states = [
                {"step": 1, "tool_results": [{"tool": "expand", "ok": True}], "ppr_anchor_content_ids": []},
                {"step": 2, "tool_results": [{"tool": "expand", "ok": True}], "ppr_anchor_content_ids": ["anchor"]},
                {"step": 3, "tool_results": [{"tool": "answer", "ok": True}], "ppr_anchor_content_ids": ["anchor"]},
            ]
            for segment in segments:
                segment.extra_fields["sandgraph_state_steps"] = states
                segment.extra_fields["reward_extra_info"]["em"] = em
            envs.append(SimpleNamespace(
                _tool_call_history=[
                    {"tool": "expand", "result": {"new_passage_ids": ["p_1"]}},
                    {"tool": "expand", "result": {"new_passage_ids": ["p_2"]}},
                ],
                _stable_id_to_hash={"p_1": "anchor", "p_2": f"new-{session}"},
                _passage_emb_by_hash={"anchor": np.array([1., 0.]), f"new-{session}": np.array(vector)},
            ))
            groups.append(segments)
        calculate_gigpo_step_advantages_for_prompt_group(groups, envs, include_process_reward=True)
        return np.array([[seg.extra_fields["step_advantage"] for seg in group] for group in groups])

    try:
        ungated = run(False)
        gated = run(True)
        assert np.max(np.abs(ungated)) > .1
        np.testing.assert_allclose(gated, ungated * (0.2 if em < 1.0 else 1.0), atol=1e-6)
    finally:
        apply_sandgraph_recipe(log=False)


def test_phi_defaults_mean_pool_and_failed_outcome_scale():
    from recipe.sandgraph.config import apply_sandgraph_recipe
    from recipe.sandgraph.step_advantage import compute_immediate_rewards_by_policy_step, phi_of_passages

    try:
        cfg = apply_sandgraph_recipe(log=False)
        assert cfg.phi_mean_pool and cfg.phi_outcome_gate
        emb = {"a": np.array([1., 0.]), "b": np.array([.6, .8])}
        assert phi_of_passages(["a", "b"], emb_by_hash=emb, anchor_embs=[emb["a"]]) == pytest.approx(.4)
        extra = {"sandgraph_state_steps": [{
            "step": 1, "tool_results": [{"tool": "expand", "ok": True}],
            "ppr_anchor_content_ids": ["a"],
        }], "reward_extra_info": {"em": 0.0}}
        env = SimpleNamespace(
            _tool_call_history=[{"tool": "expand", "result": {"new_passage_ids": ["p_2"]}}],
            _stable_id_to_hash={"p_2": "b"}, _passage_emb_by_hash=emb,
        )
        assert compute_immediate_rewards_by_policy_step(extra, 0.0, env=env)[1] == pytest.approx(.04)
    finally:
        apply_sandgraph_recipe(log=False)


@pytest.mark.parametrize("flag_source", ["state", "history"])
def test_skipped_expand_has_no_process_reward_or_new_info_key(flag_source):
    from recipe.sandgraph.config import apply_sandgraph_recipe
    from recipe.sandgraph.step_advantage import (
        compute_immediate_rewards_by_policy_step, compute_info_anchor_keys_by_policy_step,
    )

    extra = {"sandgraph_question": "q?", "sandgraph_state_steps": [
        {"step": 1, "tool_results": [{"tool": "expand", "ok": True}], "ppr_anchor_content_ids": ["a"]},
        {"step": 2, "tool_results": [{"tool": "answer", "ok": True}], "ppr_anchor_content_ids": ["a"]},
    ], "reward_extra_info": {"em": 1.0}}
    env = SimpleNamespace(
        _tool_call_history=[{"tool": "expand", "result": {"new_passage_ids": ["p_2"]}}],
        _stable_id_to_hash={"p_2": "b"}, _passage_emb_by_hash={"a": np.array([1., 0.]), "b": np.array([1., 0.])},
    )
    skipped = (extra["sandgraph_state_steps"][0]["tool_results"][0] if flag_source == "state"
               else env._tool_call_history[0]["result"])
    skipped["skipped_final_turn"] = True
    try:
        apply_sandgraph_recipe(log=False)
        rewards = compute_immediate_rewards_by_policy_step(extra, 0.0, env=env)
        assert rewards == {1: 0.0, 2: 0.0}
        keys = compute_info_anchor_keys_by_policy_step(extra, env)
        assert keys[1] == keys[2]
    finally:
        apply_sandgraph_recipe(log=False)


def test_mixed_outcomes_keep_outcome_and_turn_penalty_advantages_ungated():
    from recipe.sandgraph.config import apply_sandgraph_recipe

    def run(process, scores, penalties):
        apply_sandgraph_recipe(overrides={
            "phi_outcome_gate": True, "gigpo_gamma": 1.0, "invalid_action_penalty_coef": 0.0,
        }, log=False)
        groups, envs = [], []
        for session, (vector, em) in enumerate((([1., 0.], 1.0), ([.6, .8], 0.0))):
            groups.append(_traj("u0", session, scores[session], "hash:p_1"))
            event = {**_EXPAND_STEP, "new_passage_ids": ["p_2"],
                     "retrieval_passage_embeddings": [vector]}
            envs.append(fake_env_from_trajectory([event], graph_passages=[{
                "pid": "p_1", "text": "anchor", "emb": [1., 0.],
            }]))
            for segment in groups[-1]:
                segment.extra_fields["reward_extra_info"].update(em=em, turn_penalty=penalties[session])
        calculate_gigpo_step_advantages_for_prompt_group(groups, envs, include_process_reward=process)
        return np.array([[seg.extra_fields["step_advantage"] for seg in group] for group in groups])

    try:
        outcome = run(False, [1.0, 0.0], [.02, .06])
        process = run(True, [0.0, 0.0], [0.0, 0.0])
        combined = run(True, [1.0, 0.0], [.02, .06])
        np.testing.assert_allclose(combined, outcome + process, atol=1e-6)
        assert outcome[0, -1] > 0 and outcome[1, -1] < 0
    finally:
        apply_sandgraph_recipe(log=False)


def test_gt_potential_ig_penalizes_overexpansion_and_rewards_prune() -> None:
    """Verify GT-Potential-IG (Option B) anti-reward-hacking properties:
    1) Hop 1 finding gold passage gets positive ΔΦ > 0.
    2) Hop 2 expanding distractors gets negative ΔΦ < 0.
    3) Hop 3 pruning distractors gets positive ΔΦ > 0.
    4) Passive eviction of gold passage gets strongly negative ΔΦ << 0.
    5) Normalize-First gives non-zero step advantages to all intermediate steps.
    """
    from recipe.sandgraph.config import apply_sandgraph_recipe
    from recipe.sandgraph.step_advantage import compute_immediate_rewards_by_policy_step

    apply_sandgraph_recipe(
        overrides={
            "step_reward_mode": "gt_potential_ig",
            "igpo_norm_first": True,
            "gigpo_gamma": 0.95,
        },
        log=False,
    )
    try:
        env1 = SimpleNamespace(
            hash_id_to_text={
                "h_gold": "The director of Inception is Christopher Nolan.",
                "h_dist1": "Unrelated filler text about weather in London.",
                "h_dist2": "Another distractor passage about football.",
                "h_dist3": "More noise about cooking pasta.",
            },
            _passage_emb_by_hash={
                "h_gold": np.array([1.0, 0.0], dtype=np.float32),
                "h_dist1": np.array([0.4, 0.9], dtype=np.float32),
                "h_dist2": np.array([0.3, 0.95], dtype=np.float32),
                "h_dist3": np.array([0.2, 0.98], dtype=np.float32),
            },
            _stable_id_to_hash={
                "p_1": "h_gold",
                "p_2": "h_dist1",
                "p_3": "h_dist2",
                "p_4": "h_dist3",
            },
            _tool_call_history=[],
            _question_ner_key="q",
            _query_ner_by_query={"q": SimpleNamespace(query_embedding=np.array([1.0, 0.0], dtype=np.float32))},
        )
        # Trajectory:
        # Step 1: expand -> gets h_gold + h_dist1
        # Step 2: expand (over-expansion!) -> gets h_dist2 + h_dist3
        # Step 3: prune distractors h_dist2, h_dist3 -> back to h_gold + h_dist1
        # Step 4: answer
        states = [
            {
                "step": 1,
                "active_passage_hashes": [],
                "ppr_anchor_content_ids": [],
                "tool_results": [{"tool": "expand", "ok": True}],
                "assistant": {"is_action_valid": True},
            },
            {
                "step": 2,
                "active_passage_hashes": ["h_gold", "h_dist1"],
                "ppr_anchor_content_ids": ["h_gold", "h_dist1"],
                "tool_results": [{"tool": "expand", "ok": True}],
                "assistant": {"is_action_valid": True},
            },
            {
                "step": 3,
                "active_passage_hashes": ["h_gold", "h_dist1", "h_dist2", "h_dist3"],
                "ppr_anchor_content_ids": ["h_gold", "h_dist1", "h_dist2"],
                "tool_results": [{"tool": "prune", "ok": True}],
                "assistant": {"is_action_valid": True},
            },
            {
                "step": 4,
                "active_passage_hashes": ["h_gold", "h_dist1"],
                "ppr_anchor_content_ids": ["h_gold", "h_dist1"],
                "tool_results": [{"tool": "answer", "ok": True}],
                "assistant": {"is_action_valid": True},
            },
        ]
        extra = {
            "uid": "u_ig",
            "sandgraph_question": "Who directed Inception?",
            "reward_model": {"ground_truth": "Christopher Nolan"},
            "reward_extra_info": {"answer_reward": 1.0, "em": 1.0},
            "sandgraph_state_steps": states,
        }
        imm = compute_immediate_rewards_by_policy_step(
            extra, outcome_score=0.0, env=env1, include_process=True, apply_outcome_gate=False
        )
        # Step 1 retrieved gold -> strongly positive
        assert imm[1] > 0.8
        # Step 2 added 2 distractors after gold was already found -> negative!
        assert imm[2] < 0.0
        # Step 3 pruned the 2 distractors -> positive!
        assert imm[3] > 0.0
        # Step 4 is answer -> 0 process reward
        assert imm[4] == pytest.approx(0.0)

        # Now test passive eviction of gold passage at Step 2 -> Step 3:
        states_evict = [
            states[0],
            states[1],
            {
                "step": 3,
                "active_passage_hashes": ["h_dist1", "h_dist2", "h_dist3"],
                "ppr_anchor_content_ids": ["h_dist1", "h_dist2", "h_dist3"],
                "tool_results": [{"tool": "answer", "ok": True}],
                "assistant": {"is_action_valid": True},
            },
        ]
        extra_evict = {
            **extra,
            "reward_extra_info": {"answer_reward": 0.0, "em": 0.0},
            "sandgraph_state_steps": states_evict,
        }
        imm_evict = compute_immediate_rewards_by_policy_step(
            extra_evict, outcome_score=0.0, env=env1, include_process=True, apply_outcome_gate=False
        )
        assert imm_evict[2] < -0.8  # Massive penalty for evicting gold passage!

        # Verify Normalize-First across trajectories gives higher step 1 advantage to early stop
        segs_good = [_seg("u_ig", 0, ps, 1.0) for ps in (1, 2)]
        states_good = [
            states[0],
            {
                "step": 2,
                "active_passage_hashes": ["h_gold", "h_dist1"],
                "ppr_anchor_content_ids": ["h_gold", "h_dist1"],
                "tool_results": [{"tool": "answer", "ok": True}],
                "assistant": {"is_action_valid": True},
            },
        ]
        for s in segs_good:
            s.extra_fields.update(
                sandgraph_state_steps=states_good,
                reward_model={"ground_truth": "Christopher Nolan"},
                reward_extra_info={"answer_reward": 1.0, "em": 1.0},
            )
        segs_bad = [_seg("u_ig", 1, ps, 0.0) for ps in (1, 2, 3)]
        for s in segs_bad:
            s.extra_fields.update(
                sandgraph_state_steps=states_evict,
                reward_model={"ground_truth": "Christopher Nolan"},
                reward_extra_info={"answer_reward": 0.0, "em": 0.0},
            )
        calculate_gigpo_step_advantages_for_prompt_group(
            [segs_good, segs_bad], envs=[env1, env1], include_process_reward=True
        )
        assert segs_good[0].extra_fields["step_advantage"] > segs_bad[0].extra_fields["step_advantage"]
        # Step 2 of bad trajectory (which evicted gold) gets a strong negative step advantage!
        assert segs_bad[1].extra_fields["step_advantage"] < -0.5
    finally:
        apply_sandgraph_recipe(log=False)


def test_logprob_ig_uses_precomputed_logprob_gains() -> None:
    """Verify LogProb-IG (Option A) uses precomputed Δlog P(y* | G_t) gains and Normalize-First."""
    from recipe.sandgraph.config import apply_sandgraph_recipe
    from recipe.sandgraph.step_advantage import compute_immediate_rewards_by_policy_step

    apply_sandgraph_recipe(
        overrides={
            "step_reward_mode": "logprob_ig",
            "igpo_norm_first": True,
        },
        log=False,
    )
    try:
        env = SimpleNamespace(
            hash_id_to_text={"h1": "Christopher Nolan directed Inception.", "h2": "Noise."},
            _passage_emb_by_hash={"h1": np.array([1.0, 0.0]), "h2": np.array([0.0, 1.0])},
            _stable_id_to_hash={"p_1": "h1", "p_2": "h2"},
            _tool_call_history=[],
            _question_ner_key="q",
            _query_ner_by_query={"q": SimpleNamespace(query_embedding=np.array([1.0, 0.0]))},
        )
        states = [
            {
                "step": 1,
                "active_passage_hashes": [],
                "ppr_anchor_content_ids": [],
                "tool_results": [{"tool": "expand", "ok": True}],
                "assistant": {"is_action_valid": True},
            },
            {
                "step": 2,
                "active_passage_hashes": ["h1"],
                "ppr_anchor_content_ids": ["h1"],
                "tool_results": [{"tool": "expand", "ok": True}],
                "assistant": {"is_action_valid": True},
            },
            {
                "step": 3,
                "active_passage_hashes": ["h1", "h2"],
                "ppr_anchor_content_ids": ["h1", "h2"],
                "tool_results": [{"tool": "answer", "ok": True}],
                "assistant": {"is_action_valid": True},
            },
        ]
        extra = {
            "uid": "u_lp",
            "sandgraph_question": "Who directed Inception?",
            "reward_model": {"ground_truth": "Christopher Nolan"},
            "reward_extra_info": {"answer_reward": 1.0, "em": 1.0},
            "sandgraph_state_steps": states,
            "sandgraph_logprob_gains": {1: 1.85, 2: -0.45, 3: 0.0},
        }
        imm = compute_immediate_rewards_by_policy_step(
            extra, outcome_score=0.0, env=env, include_process=True, apply_outcome_gate=False
        )
        assert imm[1] > 1.5
        assert imm[2] < -0.3
        assert imm[3] == pytest.approx(0.0)
    finally:
        apply_sandgraph_recipe(log=False)


if __name__ == "__main__":
    test_attach_gigpo_separates_anchors()
    test_gpgpo_adds_process_on_expand()
    print("ok")

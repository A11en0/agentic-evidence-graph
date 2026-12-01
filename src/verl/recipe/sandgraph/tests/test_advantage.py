# Copyright (c) SandGraph contributors.
"""Unit tests for SandGraph multi-turn advantage routing."""

from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDict

from verl.protocol import DataProto
from verl.trainer.main_ppo_sync import compute_advantage_for_multi_trajectories
from verl.trainer.ppo.core_algos import AdvantageEstimator



def _make_outcome_batch() -> DataProto:
    # 2 trajs × 2 steps; scores 1.0 and 0.0 on last token
    rewards = torch.tensor(
        [
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
    )
    mask = torch.ones_like(rewards)
    batch = TensorDict(
        {
            "token_level_rewards": rewards,
            "response_mask": mask,
            "rm_scores": rewards.clone(),
        },
        batch_size=[4],
    )
    return DataProto(
        batch=batch,
        non_tensor_batch={
            "uid": np.array(["p0", "p0", "p0", "p0"], dtype=object),
            "session_id": np.array([0, 0, 1, 1], dtype=np.int64),
        },
    )


def test_grpo_traj_scope_broadcasts_same_adv_to_all_steps():
    out = compute_advantage_for_multi_trajectories(
        _make_outcome_batch(),
        batch_keys=[],
        adv_estimator=AdvantageEstimator.GRPO,
        norm_adv_by_std_in_grpo=False,
        config={"norm_adv_by_std_in_grpo": False, "grpo_group_scope": "traj"},
    )
    assert float(out.batch["advantages"][0, -1]) == 0.5
    assert float(out.batch["advantages"][1, -1]) == 0.5
    assert float(out.batch["advantages"][2, -1]) == -0.5
    assert float(out.batch["advantages"][3, -1]) == -0.5


def test_grpo_step_scope_matches_naive_cross_steps():
    data = _make_outcome_batch()
    out = compute_advantage_for_multi_trajectories(
        data,
        batch_keys=[],
        adv_estimator=AdvantageEstimator.GRPO,
        norm_adv_by_std_in_grpo=True,
        config={"norm_adv_by_std_in_grpo": True, "grpo_group_scope": "step"},
    )
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    naive, _ = compute_grpo_outcome_advantage(
        data.batch["token_level_rewards"],
        data.batch["response_mask"],
        data.non_tensor_batch["uid"],
        norm_adv_by_std_in_grpo=True,
    )
    assert torch.allclose(out.batch["advantages"], naive)
    traj_out = compute_advantage_for_multi_trajectories(
        _make_outcome_batch(),
        batch_keys=[],
        adv_estimator=AdvantageEstimator.GRPO,
        norm_adv_by_std_in_grpo=True,
        config={"norm_adv_by_std_in_grpo": True, "grpo_group_scope": "traj"},
    )
    assert float(out.batch["advantages"][0, -1]) != float(traj_out.batch["advantages"][0, -1])


def test_rpp_baseline_is_traj_level():
    out = compute_advantage_for_multi_trajectories(
        _make_outcome_batch(),
        batch_keys=[],
        adv_estimator=AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
        config={"grpo_group_scope": "traj"},
    )
    assert torch.allclose(out.batch["advantages"][0], out.batch["advantages"][1])
    assert torch.allclose(out.batch["advantages"][2], out.batch["advantages"][3])
    assert float(out.batch["advantages"][0, -1]) > 0
    assert float(out.batch["advantages"][2, -1]) < 0


def test_gae_is_segment_local():
    rewards = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    mask = torch.ones_like(rewards)
    values = torch.zeros_like(rewards)
    batch = TensorDict(
        {
            "token_level_rewards": rewards,
            "response_mask": mask,
            "values": values,
            "rm_scores": rewards.clone(),
        },
        batch_size=[2],
    )
    data = DataProto(
        batch=batch,
        non_tensor_batch={
            "uid": np.array(["p0", "p0"], dtype=object),
            "session_id": np.array([0, 1], dtype=np.int64),
        },
    )
    out = compute_advantage_for_multi_trajectories(
        data,
        batch_keys=[],
        adv_estimator=AdvantageEstimator.GAE,
        gamma=1.0,
        lam=1.0,
        config={"use_pf_ppo": False},
    )
    assert out.batch["advantages"].shape == rewards.shape
    assert float(out.batch["advantages"][0, -1]) > float(out.batch["advantages"][1, -1])


def test_traj_keys_from_batch_keys_use_session_only():
    """TQ keys encode turn/policy_step; traj identity is (uid, session)."""
    rewards = torch.tensor([[1.0], [1.0], [0.0], [0.0]])
    mask = torch.ones_like(rewards)
    batch = TensorDict(
        {
            "token_level_rewards": rewards,
            "response_mask": mask,
            "rm_scores": rewards.clone(),
        },
        batch_size=[4],
    )
    data = DataProto(
        batch=batch,
        non_tensor_batch={"uid": np.array(["p0"] * 4, dtype=object)},
    )
    keys = ["p0_0_0_0", "p0_0_1_1", "p0_1_0_0", "p0_1_1_1"]
    out = compute_advantage_for_multi_trajectories(
        data,
        batch_keys=keys,
        adv_estimator=AdvantageEstimator.GRPO,
        norm_adv_by_std_in_grpo=False,
        config={"norm_adv_by_std_in_grpo": False, "grpo_group_scope": "traj"},
    )
    assert float(out.batch["advantages"][0, 0]) == 0.5
    assert float(out.batch["advantages"][1, 0]) == 0.5
    assert float(out.batch["advantages"][2, 0]) == -0.5
    assert float(out.batch["advantages"][3, 0]) == -0.5

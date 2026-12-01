# Copyright (c) SandGraph contributors.
"""Unit tests for verl-agent-aligned invalid action penalty."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from tensordict import TensorDict

from verl import DataProto
from verl.trainer.main_ppo_sync import apply_invalid_action_penalty



def _make_data(scores: list[float], valids: list[float], resp_len: int = 4) -> DataProto:
    bsz = len(scores)
    rm = torch.zeros(bsz, resp_len, dtype=torch.float32)
    mask = torch.zeros(bsz, resp_len, dtype=torch.long)
    for i, score in enumerate(scores):
        mask[i, :resp_len] = 1
        rm[i, resp_len - 1] = float(score)
    batch = TensorDict(
        {
            "token_level_scores": rm.clone(),
            "response_mask": mask,
            "is_action_valid": torch.tensor(valids, dtype=torch.float32),
        },
        batch_size=[bsz],
    )
    return DataProto(batch=batch, non_tensor_batch={"uid": np.array(["u"] * bsz, dtype=object)})


class TestInvalidActionPenalty(unittest.TestCase):
    def test_subtracts_coef_on_invalid_last_token(self) -> None:
        data = _make_data(scores=[1.0, 1.0, 1.0], valids=[1.0, 0.0, 1.0])
        data, metrics = apply_invalid_action_penalty(data, invalid_action_penalty_coef=0.01)
        scores = data.batch["token_level_scores"][:, -1].tolist()
        self.assertAlmostEqual(scores[0], 1.0)
        self.assertAlmostEqual(scores[1], 0.99)
        self.assertAlmostEqual(scores[2], 1.0)
        self.assertAlmostEqual(metrics["episode/valid_action_ratio"], 2.0 / 3.0)

    def test_zero_coef_noop(self) -> None:
        data = _make_data(scores=[1.0], valids=[0.0])
        data, metrics = apply_invalid_action_penalty(data, invalid_action_penalty_coef=0.0)
        self.assertAlmostEqual(float(data.batch["token_level_scores"][0, -1]), 1.0)
        self.assertAlmostEqual(metrics["episode/valid_action_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()

# Copyright (c) SandGraph contributors.
"""Unit tests for SandGraph outcome reward (answer-terminated EM / format shaping)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from recipe.sandgraph.outcome_reward import compute_score


def _mock_em(pred: str, _ground_truth: str | list[str]) -> float:
    return 1.0 if pred.strip() == "Paris" else 0.0


class TestAnswerTerminatedEm(unittest.TestCase):
    @patch("recipe.sandgraph.outcome_reward._score_token_f1", return_value=0.0)
    @patch("recipe.sandgraph.outcome_reward._score_em", side_effect=_mock_em)
    def test_answer_terminal_scores_em_without_format_steps(self, _mock_em_fn: object, _mock_f1: object) -> None:
        result = compute_score(
            "mixture",
            "",
            "Paris",
            extra_info={
                "loop_exit_reason": "answer",
                "sandgraph_terminal": True,
                "pred_answer": "Paris",
            },
        )
        self.assertEqual(result["em"], 1.0)
        self.assertEqual(result["acc"], 1.0)
        self.assertEqual(result["structure_format"], 1.0)
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["format_reward"], 0.0)

    @patch("recipe.sandgraph.outcome_reward._score_em", side_effect=_mock_em)
    def test_non_answer_exit_zero_em(self, _mock: object) -> None:
        result = compute_score(
            "mixture",
            "",
            "Paris",
            extra_info={
                "loop_exit_reason": "format_invalid",
                "sandgraph_terminal": False,
                "pred_answer": "Paris",
            },
        )
        self.assertEqual(result["em"], 0.0)
        self.assertEqual(result["structure_format"], 0.0)
        self.assertEqual(result["score"], 0.0)

    @patch("recipe.sandgraph.outcome_reward._score_token_f1", return_value=0.0)
    @patch("recipe.sandgraph.outcome_reward._score_em", side_effect=_mock_em)
    def test_wrong_answer_terminal_em_zero(self, _mock_em_fn: object, _mock_f1: object) -> None:
        result = compute_score(
            "mixture",
            "",
            "Paris",
            extra_info={
                "loop_exit_reason": "answer",
                "sandgraph_terminal": True,
                "pred_answer": "London",
            },
        )
        self.assertEqual(result["em"], 0.0)
        self.assertEqual(result["structure_format"], 1.0)

    @patch("recipe.sandgraph.outcome_reward._score_em", side_effect=_mock_em)
    def test_ignores_solution_str_without_answer_tool(self, _mock: object) -> None:
        result = compute_score(
            "sandgraph/musique",
            '{"name":"answer","arguments":{"final_answer":"Paris"}}',
            "Paris",
            extra_info={
                "loop_exit_reason": "decode_fail",
                "sandgraph_terminal": False,
            },
        )
        self.assertEqual(result["pred_answer"], "")
        self.assertEqual(result["em"], 0.0)
        self.assertEqual(result["score"], 0.0)

    @patch("recipe.sandgraph.outcome_reward._score_em", side_effect=_mock_em)
    def test_truncated_exit_gates_em(self, _mock: object) -> None:
        result = compute_score(
            "sandgraph/musique",
            "",
            "Paris",
            extra_info={
                "pred_answer": "Paris",
                "loop_exit_reason": "response_truncated",
                "sandgraph_terminal": False,
            },
        )
        self.assertEqual(result["em"], 0.0)
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["structure_format"], 0.0)


@patch("recipe.sandgraph.outcome_reward.EARLY_STOP_PRUNE_PARITY", False)
class TestMultiToolBonusPruneAndEm(unittest.TestCase):
    """Bonus is prune.ok + EM=1 (seed expand is enough; policy expand not required)."""

    def _extra(self, **kwargs: object) -> dict:
        extra: dict = {
            "loop_exit_reason": "answer",
            "sandgraph_terminal": True,
            "pred_answer": "Paris",
        }
        extra.update(kwargs)
        return extra

    @patch("recipe.sandgraph.outcome_reward.PRUNE_TOOL_BONUS", 0.1)
    @patch("recipe.sandgraph.outcome_reward._score_token_f1", return_value=1.0)
    @patch("recipe.sandgraph.outcome_reward._score_em", side_effect=_mock_em)
    def test_em_without_prune_no_bonus(self, *_mocks: object) -> None:
        result = compute_score(
            "mixture",
            "",
            "Paris",
            extra_info=self._extra(
                sandgraph_trajectory=[{"tool_call": "expand", "ok": True}],
            ),
        )
        self.assertEqual(result["em"], 1.0)
        self.assertEqual(result["prune_tool_bonus"], 0.0)
        self.assertEqual(result["score"], 1.0)

    @patch("recipe.sandgraph.outcome_reward.PRUNE_TOOL_BONUS", 0.1)
    @patch("recipe.sandgraph.outcome_reward._score_token_f1", return_value=1.0)
    @patch("recipe.sandgraph.outcome_reward._score_em", side_effect=_mock_em)
    def test_expand_plus_prune_and_em_gets_bonus(self, *_mocks: object) -> None:
        result = compute_score(
            "mixture",
            "",
            "Paris",
            extra_info=self._extra(
                sandgraph_trajectory=[
                    {"tool_call": "expand", "ok": True},
                    {"tool_call": "prune", "ok": True, "arguments": {"passage_ids": ["p_2"]}},
                ],
            ),
        )
        self.assertEqual(result["em"], 1.0)
        self.assertEqual(result["prune_tool_bonus"], 0.1)
        self.assertAlmostEqual(result["score"], 1.1)

    @patch("recipe.sandgraph.outcome_reward.PRUNE_TOOL_BONUS", 0.1)
    @patch("recipe.sandgraph.outcome_reward._score_token_f1", return_value=1.0)
    @patch("recipe.sandgraph.outcome_reward._score_em", side_effect=_mock_em)
    def test_failed_prune_no_bonus(self, *_mocks: object) -> None:
        result = compute_score(
            "mixture",
            "",
            "Paris",
            extra_info=self._extra(
                sandgraph_trajectory=[
                    {"tool_call": "prune", "ok": False, "arguments": {"passage_ids": ["p_1"]}},
                ],
            ),
        )
        self.assertEqual(result["prune_tool_bonus"], 0.0)
        self.assertEqual(result["score"], 1.0)

    @patch("recipe.sandgraph.outcome_reward.PRUNE_TOOL_BONUS", 0.1)
    @patch("recipe.sandgraph.outcome_reward._score_token_f1", return_value=0.0)
    @patch("recipe.sandgraph.outcome_reward._score_em", side_effect=_mock_em)
    def test_prune_with_wrong_em_no_bonus(self, *_mocks: object) -> None:
        result = compute_score(
            "mixture",
            "",
            "Paris",
            extra_info=self._extra(
                pred_answer="London",
                sandgraph_trajectory=[{"tool_call": "prune", "ok": True}],
            ),
        )
        self.assertEqual(result["em"], 0.0)
        self.assertEqual(result["prune_tool_bonus"], 0.0)

    @patch("recipe.sandgraph.outcome_reward.PRUNE_TOOL_BONUS", 0.1)
    @patch("recipe.sandgraph.outcome_reward._score_token_f1", return_value=1.0)
    @patch("recipe.sandgraph.outcome_reward._score_em", side_effect=_mock_em)
    def test_state_steps_prune_ok_counts(self, *_mocks: object) -> None:
        result = compute_score(
            "mixture",
            "",
            "Paris",
            extra_info=self._extra(
                sandgraph_state_steps=[
                    {"tool_results": [{"tool": "prune", "ok": True, "removed_passage_ids": ["p_2"]}]},
                ],
            ),
        )
        self.assertEqual(result["prune_tool_bonus"], 0.1)


if __name__ == "__main__":
    unittest.main()

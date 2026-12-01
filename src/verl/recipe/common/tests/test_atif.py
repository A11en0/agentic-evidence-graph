# Copyright (c) SandGraph contributors.

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from recipe.common.atif import iter_dump_records, job_name_from_dump, record_to_atif, write_harbor_job


class AtifExportTest(unittest.TestCase):
    def test_sandgraph_record_to_atif_tool_steps(self):
        record = {
            "id": "hotpotqa:hotpotqa_1149",
            "question": "Where was David Venable born?",
            "gold_answer": "Little Rock",
            "pred_answer": "Little Rock, Arkansas",
            "session_id": 0,
            "score": 0.9,
            "advantage": -1.29,
            "metrics": {"em": 0.0, "f1": 0.8},
            "reward": {
                "score": 0.9,
                "step_rewards_by_policy_step": {"1": 0.0, "2": 0.8},
                "step_advantages_by_policy_step": {"1": -1.4, "2": 0.2},
            },
            "sandgraph_trajectory": [
                {
                    "tool_call": "expand",
                    "arguments": {"query": "birthplace"},
                    "ok": True,
                    "generation": "<expand>birthplace</expand>",
                    "thinking": "",
                    "new_passage_ids": ["p_1"],
                    "retrieval_passage_texts": ["born in Little Rock"],
                },
                {
                    "tool_call": "prune",
                    "arguments": {"passage_ids": ["p_2"]},
                    "ok": True,
                    "generation": "<prune> p_2 </prune>",
                    "thinking": "drop distractor",
                    "removed_passage_ids": ["p_2"],
                },
            ],
        }
        atif = record_to_atif(record, agent_name="sandgraph")
        self.assertEqual(atif["schema_version"], "ATIF-v1.7")
        self.assertEqual(atif["steps"][0]["source"], "user")
        tools = [step["tool_calls"][0]["function_name"] for step in atif["steps"] if step.get("tool_calls")]
        self.assertEqual(tools, ["expand", "prune"])
        expand_obs = atif["steps"][1]["observation"]["results"][0]["content"]
        self.assertIn("p_1:", expand_obs)
        self.assertEqual(atif["steps"][2]["metrics"]["extra"]["r_t"], 0.8)
        self.assertEqual(atif["extra"]["em"], 0.0)

    def test_passive_seed_expand_skips_policy_step_reward_maps(self):
        """Seed expand is in trajectory but not in step_rewards_by_policy_step."""
        record = {
            "id": "musique:musique_4732",
            "question": "urban lifestyle city?",
            "gold_answer": "Louisville",
            "pred_answer": "Louisville",
            "session_id": 0,
            "metrics": {"em": 1.0, "f1": 1.0},
            "reward": {
                "score": 1.0,
                "step_rewards_by_policy_step": {"1": 1.0, "2": 0.4, "3": 1.0, "4": 1.0},
                "step_advantages_by_policy_step": {"1": 0.7, "2": 0.3, "3": 0.7, "4": -0.7},
            },
            "sandgraph_trajectory": [
                {
                    "tool_call": "expand",
                    "arguments": {"query": "urban lifestyle city?"},
                    "ok": True,
                    "passive": True,
                    "new_passage_ids": ["p_1", "p_2"],
                    "retrieval_passage_texts": ["ky bourbon", "montana"],
                },
                {
                    "tool_call": "prune",
                    "arguments": {"passage_ids": ["p_2"]},
                    "ok": True,
                    "generation": "<prune> p_2 </prune>",
                    "removed_passage_ids": ["p_2"],
                },
                {
                    "tool_call": "expand",
                    "arguments": {"query": "urban cities in Kentucky"},
                    "ok": True,
                    "generation": "<expand> urban cities in Kentucky </expand>",
                    "new_passage_ids": ["p_3"],
                    "retrieval_passage_texts": ["Louisville"],
                },
                {
                    "tool_call": "prune",
                    "arguments": {"passage_ids": []},
                    "ok": True,
                    "generation": "<prune></prune>",
                    "removed_passage_ids": [],
                },
                {
                    "tool_call": "answer",
                    "arguments": {"final_answer": "Louisville"},
                    "ok": True,
                    "generation": "<answer> Louisville </answer>",
                },
            ],
        }
        atif = record_to_atif(record, agent_name="sandgraph")
        tool_steps = [s for s in atif["steps"] if s.get("tool_calls")]
        self.assertEqual(
            [s["tool_calls"][0]["function_name"] for s in tool_steps],
            ["expand", "prune", "expand", "prune", "answer"],
        )
        seed, first_prune, agent_expand, second_prune, answer = tool_steps
        self.assertTrue(seed["extra"].get("passive"))
        self.assertNotIn("policy_step", seed["extra"])
        self.assertNotIn("r_t", (seed.get("metrics") or {}).get("extra") or {})
        self.assertIn("passive seed", seed["observation"]["results"][0]["content"])

        self.assertEqual(first_prune["extra"]["policy_step"], 1)
        self.assertEqual(first_prune["metrics"]["extra"]["r_t"], 1.0)
        self.assertEqual(agent_expand["extra"]["policy_step"], 2)
        self.assertEqual(agent_expand["metrics"]["extra"]["r_t"], 0.4)
        self.assertEqual(second_prune["extra"]["policy_step"], 3)
        self.assertEqual(second_prune["metrics"]["extra"]["r_t"], 1.0)
        self.assertEqual(answer["extra"]["policy_step"], 4)
        self.assertEqual(answer["metrics"]["extra"]["r_t"], 1.0)

    def test_search_r1_tagged_output_pairs_search_and_observe(self):
        record = {
            "id": "nq:1",
            "question": "capital of france?",
            "output": "<think>plan</think><search>paris</search><information>Paris is the capital.</information><answer>Paris</answer>",
            "pred_answer": "Paris",
            "gold_answer": "Paris",
            "session_id": 1,
        }
        atif = record_to_atif(record, agent_name="search_r1")
        names = [step["tool_calls"][0]["function_name"] for step in atif["steps"] if step.get("tool_calls")]
        self.assertEqual(names, ["search", "answer"])
        search = next(
            step
            for step in atif["steps"]
            if step.get("tool_calls") and step["tool_calls"][0]["function_name"] == "search"
        )
        self.assertIn("Paris is the capital", search["observation"]["results"][0]["content"])

    def test_write_harbor_job_layout(self):
        payload = {
            "global_steps": 40,
            "groups": [
                {
                    "prompt_uid": "u1",
                    "question": "q?",
                    "group_mean_score": 1.0,
                    "members": [
                        {
                            "id": "hotpotqa:x",
                            "question": "q?",
                            "session_id": 0,
                            "score": 1.0,
                            "sandgraph_trajectory": [
                                {
                                    "tool_call": "answer",
                                    "arguments": {"final_answer": "A"},
                                    "ok": True,
                                    "generation": "<answer>A</answer>",
                                }
                            ],
                        }
                    ],
                }
            ],
        }
        records = iter_dump_records(payload)
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = write_harbor_job(records, tmp, job_name="r188-step-40")
            traj = json.loads((job_dir / "hotpotqa_x__s0" / "agent" / "trajectory.json").read_text())
            self.assertEqual(traj["steps"][1]["tool_calls"][0]["function_name"], "answer")
            self.assertTrue((job_dir / "config.json").is_file())
            self.assertTrue((job_dir / "result.json").is_file())
        self.assertEqual(job_name_from_dump(Path("logs/rollout/r188/40_grpo_groups.json")), "r188-step-40")


if __name__ == "__main__":
    unittest.main()

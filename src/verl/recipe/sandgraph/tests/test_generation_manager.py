# Copyright (c) SandGraph contributors.
"""Tests for Search-R1-style batched generation manager."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from recipe.sandgraph.agent_loop_manager import SandGraphGenerationManager, TrajectoryState
from recipe.sandgraph.config import SandgraphConfig
from src.pipeline.prompt import ParsedAction


@dataclass
class _FakeTokenOutput:
    token_ids: list[int]
    log_probs: list[float] | None = None


class _FakeTokenizer:
    pad_token_id = 0

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(chr(max(32, tid % 128)) for tid in token_ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=True, **kwargs):
        del messages, tools, add_generation_prompt, kwargs
        if tokenize:
            return [1, 2, 3]
        return ""


def _text_token_ids(text: str) -> list[int]:
    return [ord(c) for c in text]


def _fake_rollout_config() -> MagicMock:
    cfg = MagicMock()
    cfg.temperature = 1.0
    cfg.top_p = 1.0
    cfg.top_k = -1
    cfg.repetition_penalty = 1.0
    cfg.calculate_log_probs = False
    cfg.val_kwargs.temperature = 0.0
    cfg.val_kwargs.top_p = 1.0
    cfg.val_kwargs.top_k = -1
    return cfg


def _make_manager(llm_client, config: SandgraphConfig) -> SandGraphGenerationManager:
    with ExitStack() as stack:
        stack.enter_context(patch("recipe.sandgraph.agent_loop_manager.require_retrieve_url", return_value="http://retrieve"))
        stack.enter_context(patch("recipe.sandgraph.agent_loop_manager.require_ner_http_url", return_value="http://ner"))
        stack.enter_context(
            patch(
                "recipe.sandgraph.agent_loop_manager.require_embedding_base_url",
                return_value="http://embed",
            )
        )
        stack.enter_context(patch("recipe.sandgraph.agent_loop_manager.create_embedding_client", return_value=MagicMock()))
        stack.enter_context(patch("recipe.sandgraph.agent_loop_manager.default_embedding_model", return_value="mock-emb"))
        stack.enter_context(patch("recipe.sandgraph.agent_loop_manager.NerHttpClient", return_value=MagicMock()))
        stack.enter_context(patch("recipe.sandgraph.agent_loop_manager.RetrievalHttpClient", return_value=MagicMock()))
        stack.enter_context(
            patch(
                "recipe.sandgraph.agent_loop_manager.EmbedNerBatchExecutor",
                side_effect=lambda **kw: MagicMock(config=kw["config"]),
            )
        )
        return SandGraphGenerationManager(
            tokenizer=_FakeTokenizer(),
            llm_client=llm_client,
            config=config,
            rollout_config=_fake_rollout_config(),
        )


@pytest.mark.asyncio
async def test_active_batch_turn_loop_terminates_on_answer():
    expand_call = "<expand>capital of France</expand>"
    answer_call = "<answer>Paris</answer>"

    llm_client = AsyncMock()
    llm_client.generate = AsyncMock(
        side_effect=[
            _FakeTokenOutput(token_ids=_text_token_ids(expand_call)),
            _FakeTokenOutput(token_ids=_text_token_ids(answer_call)),
        ]
    )

    obs = {
        "ok": True,
        "prompt_messages": [{"role": "user", "content": "q"}],
        "state_observation": "",
        "ppr_anchor_content_ids": [],
    }
    env = MagicMock()
    env.build_policy_observation.return_value = obs
    env._tool_call_history = []
    env.hash_id_to_text = {}
    env.passage_hashes = []
    env._stable_id_to_hash = {}
    env._active_query_ner_key = "q"
    env._query_ner_by_query = {"q": SimpleNamespace(entities=[])}

    traj = TrajectoryState(
        uid="u1",
        session_id=0,
        raw_prompt=[{"role": "user", "content": "Where is X?"}],
        extra_info={"question": "Where is X?", "corpus_dataset": "musique", "evidence": []},
        global_steps=1,
        validate=False,
        index=0,
        reward_model={"style": "rule", "ground_truth": ["Paris"]},
        data_source="sandgraph/musique",
        env=env,
    )

    manager = _make_manager(
        llm_client,
        SandgraphConfig(max_turns=4, max_prompt_length=512, max_response_length=256),
    )

    with (
        patch.object(
            manager,
            "batch_episode_question_ner",
            new=AsyncMock(return_value={"total": 1, "requested": 1, "nonempty": 1, "q_ent_nonempty_frac": 1.0}),
        ),
        patch.object(
            manager,
            "batch_expand",
            new=AsyncMock(return_value=[{"ok": True, "new_passage_ids": ["p_1"]}]),
        ),
        patch.object(
            manager,
            "batch_answer",
            new=AsyncMock(return_value=[{"ok": True, "pred_answer": "Paris"}]),
        ),
        patch(
            "recipe.sandgraph.agent_loop_manager.get_prompt_ids",
            return_value=[1, 2, 3],
        ),
    ):
        outputs = await manager.run_batch([traj], manager._policy_sampling_params(False))

    assert len(outputs) == 2  # one segment per policy turn
    assert outputs[-1].extra_fields["sandgraph_terminal"] is True
    assert outputs[-1].extra_fields["pred_answer"] == "Paris"
    assert llm_client.generate.await_count == 2


@pytest.mark.parametrize("tool", ["expand", "prune", "verify"])
def test_invalid_then_final_skipped_action_preserves_generation_alignment(tool):
    from recipe.sandgraph.rollout_metrics import (
        _count_valid_action_steps, trajectory_has_effective_prune, trajectory_has_gated_verify,
    )

    env = SimpleNamespace(
        _tool_call_history=[], hash_id_to_text={}, passage_hashes=[], _stable_id_to_hash={},
        _active_query_ner_key="q", _query_ner_by_query={"q": SimpleNamespace(entities=[])},
    )
    def record(name, arguments, result, **kwargs):
        env._tool_call_history.append({"tool": name, "arguments": arguments, "result": result, **kwargs})
    env._record_tool_history = record
    traj = TrajectoryState(
        uid="u0", session_id=0, raw_prompt=[], extra_info={"question": "q"}, global_steps=0,
        validate=False, index=0, reward_model={}, data_source="test", env=env,
    )
    manager = _make_manager(AsyncMock(), SandgraphConfig())
    manager._reasoning_note = lambda work: ""
    invalid = traj.begin_policy_turn([1])
    invalid.response_ids = [2]
    invalid.assistant_message = {"generation": "INVALID", "thinking": "first"}
    asyncio.run(manager._execute_tools_turn([traj], allow_retrieval=True))
    record("prune", {}, {"ok": True, "removed_passage_ids": []}, passive=True)
    final = traj.begin_policy_turn([1])
    final.response_ids = [3]
    final.parsed_actions = [ParsedAction(name=tool, arguments={})]
    final.assistant_message = {"generation": "FINAL_" + tool, "thinking": "last"}
    asyncio.run(manager._execute_tools_turn([traj], allow_retrieval=False))
    outputs = manager._finalize_outputs([traj])
    assert len(outputs) == 2
    assert final.is_action_valid is False
    event = traj.extra_fields["sandgraph_trajectory"][-1]
    assert event["generation"] == "FINAL_" + tool
    assert event["thinking"] == "last"
    assert event["skipped_final_turn"] and not event["ok"]
    assert traj.state_steps[-1]["tool_results"][0]["skipped_final_turn"]
    assert not trajectory_has_effective_prune(traj.extra_fields)
    assert not trajectory_has_gated_verify(traj.extra_fields)
    assert _count_valid_action_steps(traj.state_steps) == 0


def test_policy_sampling_uses_stop_sequences():
    from src.pipeline.prompt import STOP_SEQUENCES

    manager = _make_manager(AsyncMock(), SandgraphConfig(max_response_length=256))
    assert manager._policy_sampling_params(False)["stop"] == list(STOP_SEQUENCES)


@pytest.mark.parametrize("raw, expected", [
    ("<reasoning>first</reasoning><think>avoid <prune>p_1</prune></think><answer>Paris</answer>", "answer"),
    ("<think>first</think><reasoning>avoid <prune>p_1</prune></reasoning><answer>Paris</answer>", "answer"),
    ("<reasoning>first</reasoning><prune>p_1</prune><reasoning>later</reasoning><expand>next</expand>", "prune"),
    ("<reasoning>unclosed <prune>p_1</prune>", None),
])
def test_generation_uses_same_action_boundary_as_postprocess(raw, expected):
    llm = AsyncMock()
    llm.generate.return_value = _FakeTokenOutput(_text_token_ids(raw))
    manager = _make_manager(llm, SandgraphConfig(max_response_length=1024))
    manager._sampling_params = {}
    env = MagicMock()
    env.build_policy_observation.return_value = {"prompt_messages": [], "ppr_anchor_content_ids": []}
    traj = TrajectoryState(
        uid="u0", session_id=0, raw_prompt=[], extra_info={"question": "q"}, global_steps=0,
        validate=False, index=0, reward_model={}, data_source="test", env=env,
    )
    asyncio.run(manager._generate_turn([traj]))
    actions = traj.current_segment.parsed_actions
    assert ([a.name for a in actions] or [None]) == [expected]

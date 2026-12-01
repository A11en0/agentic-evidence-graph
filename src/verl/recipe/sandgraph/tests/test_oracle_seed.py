# Copyright (c) SandGraph contributors.
"""Oracle seed tests (legacy API removed; kept as smoke construct)."""

from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

from recipe.sandgraph.agent_loop_manager import SandGraphGenerationManager, TrajectoryState
from recipe.sandgraph.config import SandgraphConfig


class _FakeTokenizer:
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        del add_special_tokens, return_tensors
        return {"input_ids": [ord(c) % 100 + 1 for c in str(text)[:32]]}

    def decode(self, token_ids, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(chr(max(32, tid % 128)) for tid in token_ids)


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


def _make_manager() -> SandGraphGenerationManager:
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
            llm_client=AsyncMock(),
            config=SandgraphConfig(max_turns=1, max_prompt_length=512, max_response_length=64),
            rollout_config=_fake_rollout_config(),
        )


def test_manager_constructs_with_unified_config():
    manager = _make_manager()
    assert manager.config.max_turns == 1
    assert manager.config.max_prompt_length == 512
    assert manager.embed_ner_batch_executor is not None
    traj = TrajectoryState(
        uid="u1",
        session_id=0,
        raw_prompt=[{"role": "user", "content": "Q?"}],
        extra_info={"question": "Who wrote X?", "corpus_dataset": "musique", "evidence": []},
        global_steps=1,
        validate=False,
        index=0,
        reward_model={"style": "rule", "ground_truth": ["X"]},
        data_source="sandgraph/musique",
    )
    assert traj.extra_fields["sandgraph_question"] == "Who wrote X?"

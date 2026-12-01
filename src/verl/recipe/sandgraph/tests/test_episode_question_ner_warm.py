"""Unit tests for episode-question NER warm (no retrieve)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from recipe.sandgraph.config import SandgraphPipelineConfig
from src.pipeline.graph_env import LocalGraphEnv
from src.pipeline.embed_ner_batch_executor import EmbedNerBatchExecutor


def _make_env(question: str = "Who founded Acme Corp in Paris?") -> LocalGraphEnv:
    cfg = SandgraphPipelineConfig(
        embedding_model=MagicMock(),
        retrieve_topk=3,
    )
    return LocalGraphEnv(
        config=cfg,
        question=question,
    )


def test_store_episode_question_seed() -> None:
    question = "Who founded Acme Corp in Paris?"
    env = _make_env(question=question)
    assert question not in env._query_ner_by_query
    assert env._active_query_ner_key is None

    entities = ["Acme Corp", "Paris"]
    emb_dim = 4
    env.store_query_ner(
        question,
        entities,
        np.ones((len(entities), emb_dim), dtype=np.float32),
        np.ones(emb_dim, dtype=np.float32),
    )

    stored = env._query_ner_by_query[env._active_query_ner_key]
    assert list(stored.entities) == entities
    assert env._active_query_ner_key == question.strip()


def test_encode_questions_dedups_and_batches_ner() -> None:
    q1 = "Who founded Acme Corp?"
    q2 = "Where is Paris?"
    spacy = MagicMock()
    spacy.questions_ner.return_value = {
        q1: {"Acme Corp"},
        q2: {"Paris"},
    }
    emb = MagicMock()

    def _encode(texts, **kwargs):
        del kwargs
        return np.ones((len(texts), 3), dtype=np.float32)

    emb.encode.side_effect = _encode
    emb.encode_queries.side_effect = _encode
    cfg = SandgraphPipelineConfig(
        embedding_model=emb,
        embedding_batch_size=8,
        spacy_ner_pipe_batch_size=8,
    )
    executor = EmbedNerBatchExecutor(
        config=cfg,
        retrieval_client=MagicMock(),
        ner_client=spacy,
    )

    out = executor.encode_questions([q1, q2, q1])  # duplicate question text at index 2

    spacy.questions_ner.assert_called_once()
    ner_args = spacy.questions_ner.call_args.args[0]
    assert set(ner_args) == {q1, q2}
    assert len(out) == 3
    assert out[0].entities == ["Acme Corp"]
    assert out[2].entities == ["Acme Corp"]
    assert out[1].entities == ["Paris"]
    assert out[0].query_embedding.shape == (3,)
    assert emb.encode_queries.call_count == 1
    assert emb.encode.call_count == 1

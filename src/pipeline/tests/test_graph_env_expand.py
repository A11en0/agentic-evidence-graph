"""Unit tests for LocalGraphEnv.apply_expand."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import numpy as np

from recipe.sandgraph.config import SandgraphPipelineConfig
from src.common.hash_utils import compute_mdhash_id
from src.common.retrieval_http_client import RetrievalPassage
from src.pipeline.graph_env import LocalGraphEnv
from src.pipeline.graph_types import PassageNerResult


def _make_env() -> LocalGraphEnv:
    return LocalGraphEnv(
        config=SandgraphPipelineConfig(embedding_model=MagicMock(), retrieve_topk=3),
        question="Who directed X?",
    )


def _passage(text: str) -> RetrievalPassage:
    emb = np.ones(4, dtype=np.float32)
    return RetrievalPassage(
        passage_hash=compute_mdhash_id(text, "passage-"),
        text=text,
        score=1.0,
        embedding=emb,
    )


class TestApplyExpand(unittest.TestCase):
    def test_ingest_new_passages(self) -> None:
        env = _make_env()
        passage = _passage("A passage about Paris.")
        result = env.apply_expand(
            [passage],
            PassageNerResult(passage_ner={passage.passage_hash: []}),
            "Where is Paris?",
            [],
            np.zeros((0, 0), dtype=np.float32),
            np.ones(4, dtype=np.float32),
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["new_passage_ids"], ["p_1"])
        self.assertEqual(env.passage_hashes, [passage.passage_hash])

    def test_missing_ner_still_stores_and_shows_passage(self) -> None:
        env = _make_env()
        passage = _passage("A passage with no NER entry.")
        result = env.apply_expand(
            [passage],
            PassageNerResult(passage_ner={}),
            "Where?",
            [],
            np.zeros((0, 0), dtype=np.float32),
            np.ones(4, dtype=np.float32),
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["new_passage_ids"], ["p_1"])
        self.assertEqual(env.passage_hashes, [passage.passage_hash])
        self.assertEqual(env._passage_ner[passage.passage_hash], [])
        self.assertNotIn(passage.passage_hash, env._excluded_passage_hashes)
        _, passages, _ = env.format_graph_state()
        self.assertEqual([row["passage_id"] for row in passages], ["p_1"])


if __name__ == "__main__":
    unittest.main()

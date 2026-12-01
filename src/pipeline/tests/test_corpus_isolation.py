from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.common.hash_utils import compute_mdhash_id
from src.common.retrieval_http_server import DenseSearchRetriever
from recipe.sandgraph.config import SandgraphPipelineConfig
from src.pipeline.graph_env import LocalGraphEnv
from src.pipeline.graph_types import PassageNerResult
from src.common.retrieval_http_client import RetrievalPassage, RetrievalHttpClient


def _passage(text: str, value: float = 1.0) -> RetrievalPassage:
    return RetrievalPassage(
        passage_hash=compute_mdhash_id(text, "passage-"),
        text=text,
        score=value,
        embedding=np.full(4, value, dtype=np.float32),
    )


def test_env_retains_exact_payload_without_corpus_api() -> None:
    env = LocalGraphEnv(config=SandgraphPipelineConfig(), question="q?")
    passage = _passage("1974: This is content, not a chunk index.")
    result = env.apply_expand(
        [passage],
        PassageNerResult(passage_ner={passage.passage_hash: []}),
        "q?",
        [],
        np.zeros((0, 0), dtype=np.float32),
        np.ones(4, dtype=np.float32),
    )

    assert result["new_passage_ids"] == ["p_1"]
    assert env.hash_id_to_text[passage.passage_hash] == passage.text
    np.testing.assert_array_equal(env._passage_emb_by_hash[passage.passage_hash], passage.embedding)
    assert not hasattr(env, "hash_ids")
    assert not hasattr(env, "get_all_embeddings")


def test_numeric_text_prefix_does_not_create_passage_adjacency() -> None:
    first = _passage("5:55 is an album.")
    second = _passage("16:9 is an aspect ratio.")
    env = LocalGraphEnv(config=SandgraphPipelineConfig(), question="q?")
    env.apply_expand(
        [first, second],
        PassageNerResult(passage_ner={first.passage_hash: [], second.passage_hash: []}),
        "q?",
        [],
        np.zeros((0, 0), dtype=np.float32),
        np.ones(4, dtype=np.float32),
    )

    assert env.graph is not None
    assert env.graph.ecount() == 0


def test_env_ingests_and_retains_retrieval_payload_after_prune() -> None:
    passage = _passage("A retrieved passage about Paris.")
    env = LocalGraphEnv(
        config=SandgraphPipelineConfig(),
        question="Where?",
    )
    result = env.apply_expand(
        [passage],
        PassageNerResult(passage_ner={passage.passage_hash: []}),
        "Where?",
        [],
        np.zeros((0, 0), dtype=np.float32),
        np.ones(4, dtype=np.float32),
    )
    assert result["ok"]
    assert env.hash_id_to_text[passage.passage_hash] == passage.text
    assert passage.passage_hash in env._passage_ner
    assert env.prune(passage_ids=["p_1"])["ok"]
    assert env.passage_hashes == []
    assert passage.passage_hash in env._excluded_passage_hashes
    assert env.hash_id_to_text[passage.passage_hash] == passage.text


def test_retrieval_payload_uses_document_contents() -> None:
    client = RetrievalHttpClient(retrieve_url="http://unused/retrieve")
    text = "Exact indexed passage."
    valid = {
        "document": {"contents": text},
        "passage_embedding": [1.0, 0.0],
        "score": 0.5,
    }
    passage = client._passages_from_row([valid], budget=1)[0]
    assert passage.text == text
    assert passage.passage_hash == compute_mdhash_id(text, "passage-")

    invalid = dict(valid, passage_embedding=[])
    with pytest.raises(RuntimeError, match="invalid passage_embedding"):
        client._passages_from_row([invalid], budget=1)

    missing = {"document": {}, "passage_embedding": [1.0], "score": 0.5}
    with pytest.raises(RuntimeError, match="document.contents"):
        client._passages_from_row([missing], budget=1)


def test_dense_retriever_returns_search_r1_plus_embedding(tmp_path) -> None:
    texts = ["first passage", "second passage"]
    hashes = [compute_mdhash_id(text, "passage-") for text in texts]
    vectors = [
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
    ]
    path = tmp_path / "passages.parquet"
    pd.DataFrame({"hash_id": hashes, "text": texts, "embedding": vectors}).to_parquet(path)
    encoder = MagicMock()
    encoder.encode_query.return_value = np.array([0.0, 1.0], dtype=np.float32)
    retriever = DenseSearchRetriever(
        embedding_model=encoder,
        db_filename=str(path),
        top_k=1,
    )

    rows = retriever._batch_retrieve_api(["query"], num=1, return_scores=True)
    hit = rows[0][0]
    assert hit["document"] == {"contents": texts[1]}
    assert hit["passage_embedding"] == [0.0, 1.0]
    assert hit["score"] == pytest.approx(1.0)
    assert "raw_text" not in hit
    assert "hash_id" not in hit["document"]


def test_dense_retriever_tie_breaks_by_index_row(tmp_path) -> None:
    texts = [f"passage {index}" for index in range(10)]
    hashes = [compute_mdhash_id(text, "passage-") for text in texts]
    vectors = [np.array([1.0, 0.0], dtype=np.float32) for _ in texts]
    path = tmp_path / "passages.parquet"
    pd.DataFrame({"hash_id": hashes, "text": texts, "embedding": vectors}).to_parquet(path)
    encoder = MagicMock()
    encoder.encode_query.return_value = np.array([1.0, 0.0], dtype=np.float32)
    retriever = DenseSearchRetriever(embedding_model=encoder, db_filename=str(path), top_k=3)

    rows = retriever._batch_retrieve_api(["query"], num=3, return_scores=True)

    assert [hit["document"]["contents"] for hit in rows[0]] == texts[:3]


def test_passage_parquet_rows_remain_available(tmp_path) -> None:
    texts = ["first", "second"]
    vectors = [
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
    ]
    path = tmp_path / "passages.parquet"
    pd.DataFrame(
        {
            "hash_id": [compute_mdhash_id(text, "passage-") for text in texts],
            "text": texts,
            "embedding": vectors,
        }
    ).to_parquet(path)

    retriever = DenseSearchRetriever(embedding_model=MagicMock(), db_filename=str(path), top_k=1)

    np.testing.assert_array_equal(np.asarray(retriever.passage_store.get_all_embeddings()), np.stack(vectors))


def test_local_graph_env_owns_graph_state() -> None:
    env = LocalGraphEnv(
        config=SandgraphPipelineConfig(embedding_model=MagicMock()),
        question="q?",
    )
    assert isinstance(env.hash_id_to_text, dict)
    assert env.graph is None

"""Sentence ownership survives NER batching, caching, HTTP, and active-graph rebuilds."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from recipe.sandgraph.config import SandgraphConfig
from src.common.hash_utils import compute_mdhash_id
from src.common.retrieval_http_client import RetrievalPassage
from src.pipeline.embed_ner_batch_executor import EmbedNerBatchExecutor
from src.pipeline.graph_env import LocalGraphEnv
from src.pipeline.graph_types import PassageNerResult


def _ner(tmp_path, monkeypatch):
    import spacy
    from src.common.spacy_ner import SpacyNER

    def doc(text):
        names = [name for name in ("Alpha", "Beta") if name in text]
        return SimpleNamespace(ents=[
            SimpleNamespace(label_="PERSON", text=name, sent=SimpleNamespace(text=text)) for name in names
        ])
    model = MagicMock()
    model.pipe.side_effect = lambda texts, **kwargs: map(doc, texts)
    monkeypatch.setattr(spacy, "load", lambda name: model)
    ner = SpacyNER("test", str(tmp_path / "ner.json"), use_gpu=False)
    return ner, model


def _fixture_result():
    vectors = {"Alpha": np.array([1., 0.]), "Beta": np.array([0., 1.]),
               "Alpha met Beta.": np.array([.6, .8]), "Beta.": np.array([1., 0.])}
    passages = [RetrievalPassage(compute_mdhash_id(text, "passage-"), text, 1., vectors["Alpha"])
                for text in ("Alpha met Beta.", "Beta.")]
    return vectors, passages


def test_batched_short_sentence_does_not_change_episode_ppr(tmp_path, monkeypatch):
    ner, _ = _ner(tmp_path, monkeypatch)
    vectors, (current, foreign) = _fixture_result()
    embedding = MagicMock()
    embedding.encode.side_effect = lambda texts, **kwargs: np.stack([vectors[text] for text in texts])
    cfg = SandgraphConfig(embedding_model=embedding, max_iterations=3, iteration_threshold=.1)
    executor = EmbedNerBatchExecutor(cfg, None, ner)
    weights = []
    for batch in ([[current]], [[current], [foreign]]):
        result = executor._stage_passage_ner(batch)
        env = LocalGraphEnv(cfg, "Alpha?")
        env.apply_expand([current], result, "Alpha?", ["Alpha"], np.array([vectors["Alpha"]]), vectors["Alpha"])
        assert env._passage_sentence_to_entities[current.passage_hash] == {current.text: ["Alpha", "Beta"]}
        assert compute_mdhash_id(foreign.text, "sentence-") not in env._sentence_to_entity_hashes
        weights.append(env.ppr_node_weights())
    np.testing.assert_array_equal(*weights)


def test_ner_ownership_survives_memory_and_disk_cache(tmp_path, monkeypatch):
    ner, model = _ner(tmp_path, monkeypatch)
    texts = {"h1": "Alpha met Beta.", "h2": "Beta."}
    fresh = ner.batch_ner_with_sentences(texts, 2)
    assert fresh[2] == {"h1": {texts["h1"]: ["Alpha", "Beta"]}, "h2": {texts["h2"]: ["Beta"]}}
    assert ner.batch_ner_with_sentences(texts, 2) == fresh
    assert model.pipe.call_count == 1
    reloaded, model = _ner(tmp_path, monkeypatch)
    assert reloaded.batch_ner_with_sentences(texts, 2) == fresh
    model.pipe.assert_not_called()
    assert reloaded.batch_ner(texts, 2) == fresh[:2]


def test_http_ner_transmits_passage_sentence_ownership(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.common.ner_http_client import NerHttpClient
    from src.common.ner_http_server import create_app

    ner, _ = _ner(tmp_path, monkeypatch)
    service = TestClient(create_app(ner))
    client = NerHttpClient("http://testserver")
    monkeypatch.setattr(client, "_post", lambda path, payload: service.post(path, json=payload).json())
    assert client.batch_ner_with_sentences({"h1": "Beta."}, 1)[2] == {"h1": {"Beta.": ["Beta"]}}


def test_http_ner_rejects_service_without_sentence_ownership(monkeypatch):
    from src.common.ner_http_client import NerHttpClient

    client = NerHttpClient("http://testserver")
    monkeypatch.setattr(client, "_post", lambda *args: {"entities": {}, "sentence_to_entities": {}})
    with pytest.raises(RuntimeError, match="sentence ownership"):
        client.batch_ner_with_sentences({"h1": "Beta."})


@pytest.mark.parametrize("scoped", [None, {}, {"foreign": {"Beta.": ["Beta"]}}])
def test_aggregate_fallback_only_when_scoped_result_is_not_provided(scoped):
    vectors, (current, _) = _fixture_result()
    env = LocalGraphEnv(SandgraphConfig(), "Alpha?")
    result = PassageNerResult(
        passage_ner={current.passage_hash: ["Alpha", "Beta"]},
        sentence_to_entities={current.text: ["Alpha", "Beta"]},
        passage_sentence_to_entities=scoped,
        entity_emb_by_hash={compute_mdhash_id(e, "entity-"): vectors[e] for e in ("Alpha", "Beta")},
        entity_hash_to_text={compute_mdhash_id(e, "entity-"): e for e in ("Alpha", "Beta")},
        sentence_emb_by_hash={compute_mdhash_id(current.text, "sentence-"): vectors[current.text]},
    )
    env.apply_expand([current], result, "Alpha?", [], np.zeros((0, 0)), vectors["Alpha"])
    assert bool(env._sentence_to_entity_hashes) == (scoped is None)


def test_sync_graph_global_fixture_fallback_and_active_only_merge():
    vectors, (current, _) = _fixture_result()
    env = LocalGraphEnv(SandgraphConfig(), "Alpha?")
    env.apply_expand([current], PassageNerResult(
        passage_ner={current.passage_hash: ["Alpha", "Beta"]},
        passage_sentence_to_entities={current.passage_hash: {}},
        entity_emb_by_hash={compute_mdhash_id(e, "entity-"): vectors[e] for e in ("Alpha", "Beta")},
        entity_hash_to_text={compute_mdhash_id(e, "entity-"): e for e in ("Alpha", "Beta")},
    ), "Alpha?", [], np.zeros((0, 0)), vectors["Alpha"])
    env._global_sentence_to_entities = {"Beta.": ["Beta"]}
    env.sync_graph()
    assert compute_mdhash_id("Beta.", "sentence-") in env._sentence_to_entity_hashes
    env._passage_sentence_to_entities[current.passage_hash] = {current.text: ["Alpha", "Beta"]}
    env.sync_graph()
    assert compute_mdhash_id("Beta.", "sentence-") not in env._sentence_to_entity_hashes
    assert compute_mdhash_id(current.text, "sentence-") in env._sentence_to_entity_hashes

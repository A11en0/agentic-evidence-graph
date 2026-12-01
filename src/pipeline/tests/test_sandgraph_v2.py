"""SandGraph-v2 graph navigation, retrieval pushdown, and action protocol regressions."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from recipe.sandgraph.config import SandgraphConfig, resolve_sandgraph_config
from src.common.hash_utils import compute_mdhash_id
from src.common.retrieval_http_client import RetrievalHttpClient, RetrievalPassage
from src.common.retrieval_http_server import DenseSearchRetriever, create_app, passage_to_document_contents
from src.pipeline.embed_ner_batch_executor import EmbedNerBatchExecutor
from src.pipeline.graph_env import LocalGraphEnv
from src.pipeline.graph_types import PassageNerResult
from src.pipeline.graph_utils import blend_ppr_seed_weights
from src.pipeline.prompt import (
    extract_reasoning_note, format_action_trace,
    parse_combined_prune_and_expand, postprocess_response,
)


class _Tokenizer:
    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        return self.encode("\n".join(message["content"] for message in messages))


_VECTORS = dict(zip(["Alpha", "Beta", "Gamma", "Delta", "Echo"], np.eye(5, dtype=np.float32)))


def _seed(env, query, entity):
    env.store_query_ner(query, [entity], np.array([_VECTORS[entity]]), _VECTORS[entity])


def _ingest(env, texts, entities, query="Alpha director spouse?", seed_entity="Alpha", **kwargs):
    passages = [RetrievalPassage(compute_mdhash_id(text, "passage-"), text, 1.0,
                                 _VECTORS[seed_entity]) for text in texts]
    ner = PassageNerResult(
        passage_ner={passage.passage_hash: ents for passage, ents in zip(passages, entities)},
        entity_emb_by_hash={compute_mdhash_id(e, "entity-"): _VECTORS[e]
                            for ents in entities for e in ents},
        entity_hash_to_text={compute_mdhash_id(e, "entity-"): e for ents in entities for e in ents},
    )
    return env.apply_expand(passages, ner, query, [seed_entity], np.array([_VECTORS[seed_entity]]),
                            _VECTORS[seed_entity], **kwargs)


def _env(**kwargs):
    # No propagation makes the shift of reset mass between question and subquery explicit.
    return LocalGraphEnv(SandgraphConfig(max_iterations=1, **kwargs), "Alpha director spouse?")


def test_dual_seed_retains_first_hop_and_legacy_ablation():
    env = _env(obs_expand_anchor_top_k=2)
    _ingest(env, ["Alpha directed by Beta", "Beta married Gamma", "Beta met Delta", "Beta met Echo"],
            [["Alpha", "Beta"], ["Beta", "Gamma"], ["Beta", "Delta"], ["Beta", "Echo"]])
    _seed(env, "Beta spouse?", "Beta")
    weights = env.ppr_node_weights()
    state, ranked, anchors = env.format_graph_state()
    assert ranked[0]["passage_id"] == "p_1"
    assert env._stable_id_to_hash["p_1"] in anchors
    assert "`p_1`" not in state.split("## Prune Candidates")[1]
    env.config.ppr_question_seed_alpha = 0.0
    legacy_weights = env.ppr_node_weights()
    np.testing.assert_array_equal(legacy_weights, env._seed_node_weights(env._query_ner_by_query["Beta spouse?"]))
    a_index = env.node_name_to_vertex_idx[compute_mdhash_id("Alpha", "entity-")]
    assert weights[a_index] > legacy_weights[a_index]
    env.config.ppr_question_seed_alpha = 1.0
    question_weights = env._seed_node_weights(env._query_ner_by_query[env._question_ner_key])
    np.testing.assert_allclose(env.ppr_node_weights(), question_weights / question_weights.sum())


def test_seed_blend_normalizes_independently_and_handles_zero_vectors():
    np.testing.assert_allclose(blend_ppr_seed_weights(np.array([100., 0.]), np.array([0., 1.]), .6), [.6, .4])
    np.testing.assert_allclose(blend_ppr_seed_weights(np.zeros(2), np.array([0., 1.]), .6), [0., .4])
    assert np.isfinite(blend_ppr_seed_weights(np.zeros(2), np.zeros(2), .6)).all()


def test_original_question_replaces_first_query_fallback():
    env = _env()
    _seed(env, "Beta?", "Beta")
    assert env._question_ner_key == "Beta?"
    _seed(env, env.question.rstrip("?"), "Alpha")
    assert env._question_ner_key == env.question.rstrip("?")
    _seed(env, "Gamma?", "Gamma")
    assert env._question_ner_key == env.question.rstrip("?")


def test_frontier_entities_win_truncation_and_disappear_after_exploration():
    env = _env(obs_anchor_entities_top_k=1, anchor_entities_top_k=1)
    _ingest(env, ["Alpha directed by Beta"], [["Alpha", "Beta"]])
    anchor_section = env.format_graph_state()[0].split("## Anchor Passages and Entities")[1]
    assert "  1. Beta" in anchor_section
    assert "  1. Alpha" not in anchor_section
    assert env.get_top_frontier_entities() == ["Beta"]
    env.config.prioritize_frontier_anchors = False
    assert "  1. Alpha" in env.format_graph_state()[0].split("## Anchor Passages and Entities")[1]
    _seed(env, "BETA spouse?", "Beta")
    assert env.get_top_frontier_entities() == []
    assert env.get_top_frontier_entities(limit=0) == []


def _retriever(tmp_path, texts, scores):
    path = tmp_path / "passages.parquet"
    pd.DataFrame({"hash_id": [f"corpus-{i}" for i in range(len(texts))], "text": texts,
                  "embedding": [np.array([s, 0.], dtype=np.float32) for s in scores]}).to_parquet(path)
    encoder = MagicMock()
    encoder.encode_query.return_value = np.array([1., 0.], dtype=np.float32)
    return DenseSearchRetriever(embedding_model=encoder, db_filename=str(path))


def test_retrieval_excludes_normalized_hashes_and_boosts_bridge(tmp_path):
    texts = ["0: Top zero\nseen", "1: Top one\nseen", "2: Ordinary\nbody", "3: Beta\nbridge"]
    retriever = _retriever(tmp_path, texts, [1., .99, .98, .96])
    blocked = [compute_mdhash_id(passage_to_document_contents(text), "passage-") for text in texts[:2]]
    dense = retriever.batch_search(["q"], num=2, exclude_hashes=blocked)[0]
    assert dense[0]["contents"].startswith("Ordinary")
    docs, scores = retriever.batch_search(["q"], num=2, return_score=True, exclude_hashes=[blocked],
                                          anchor_entities=[["beta"]], anchor_boost=.05)
    assert docs[0][0]["contents"].startswith("Beta")
    assert scores[0][0] > scores[0][1]
    client = RetrievalHttpClient("http://unused")
    rows = retriever._batch_retrieve_api(["q"], num=2, exclude_hashes=blocked,
                                        anchor_entities=[["Beta"]])
    assert not set(p.passage_hash for p in client._passages_from_row(rows[0], 2)) & set(blocked)
    np.testing.assert_allclose(rows[0][0]["passage_embedding"], [.96, 0.])


def test_retrieval_refills_beyond_oversampling_pool_without_second_encode(tmp_path):
    texts = [f"{i}: Passage {i}" for i in range(70)]
    retriever = _retriever(tmp_path, texts, np.arange(70, 0, -1))
    blocked = retriever.passage_store.passage_hashes[:55]
    docs = retriever.batch_search(["q"], num=3, exclude_hashes=[blocked])[0]
    assert [doc["contents"] for doc in docs] == ["Passage 55", "Passage 56", "Passage 57"]
    assert retriever.embedding_model.encode_query.call_count == 1
    assert retriever.batch_search(["q"], num=3, exclude_hashes=retriever.passage_store.passage_hashes) == [[]]


def test_retrieval_options_keep_blank_query_alignment_and_http_contract(tmp_path):
    retriever = _retriever(tmp_path, ["Alpha", "Beta", "Gamma"], [1., 1., 1.])
    hashes = retriever.passage_store.passage_hashes
    body = {"queries": ["q", "", "q"], "topk": 1, "exclude_hashes": [[hashes[0]], [], [hashes[1]]],
            "anchor_entities": [["Beta"], [], ["Gamma"]], "anchor_boost": .05}
    with TestClient(create_app(retriever, 5)) as client:
        response = client.post("/retrieve", json=body)
        assert response.status_code == 200
        rows = response.json()["result"]
        assert [row[0]["document"]["contents"] if row else None for row in rows] == ["Beta", None, "Gamma"]
        assert client.post("/retrieve", json={**body, "exclude_hashes": [[hashes[0]]]}).status_code == 422
        old = client.post("/retrieve", json={"queries": ["q"], "topk": 2}).json()["result"]
        assert [hit["document"]["contents"] for hit in old[0]] == ["Alpha", "Beta"]


def test_client_sends_options_only_when_nonempty(monkeypatch):
    requests = []
    response = MagicMock()
    response.__enter__.return_value.read.return_value = b'{"result": [[], []]}'

    def urlopen(url, **kwargs):
        requests.append(json.loads(kwargs["data"]))
        return response

    monkeypatch.setattr("src.common.retrieval_http_client.direct_urlopen", urlopen)
    client = RetrievalHttpClient("http://unused")
    client.retrieve_batch(["a", "b"], 3)
    client.retrieve_batch(["a", "b"], 3, exclude_hashes_batch=[[], []], anchor_entities_batch=[[], []])
    assert requests[0] == requests[1] == {"queries": ["a", "b"], "topk": 3, "return_scores": True}
    client.retrieve_batch(["a", "b"], 3, exclude_hashes_batch=[["hash"], []],
                          anchor_entities_batch=[[], ["Beta"]], anchor_boost=.05)
    assert requests[-1]["exclude_hashes"] == [["hash"], []]
    assert requests[-1]["anchor_entities"] == [[], ["Beta"]]
    assert requests[-1]["anchor_boost"] == .05
    with pytest.raises(ValueError, match="one row per query"):
        client.retrieve_batch(["a", "b"], 3, exclude_hashes_batch=[["hash"]])


def test_executor_forwards_retrieval_options_without_extra_calls():
    client = MagicMock()
    client.retrieve_batch.return_value = [[], []]
    executor = EmbedNerBatchExecutor(SandgraphConfig(), client, MagicMock())
    executor._stage_embed_queries = MagicMock(return_value=np.zeros((2, 5)))
    executor._stage_query_ner = MagicMock(return_value=[])
    executor.retrieve_ner_encode(["a", "b"], 5, exclude_hashes_batch=[["hash"], []],
                                 anchor_entities_batch=[[], ["Beta"]], anchor_boost=.05)
    client.retrieve_batch.assert_called_once_with(["a", "b"], 5, exclude_hashes_batch=[["hash"], []],
                                                   anchor_entities_batch=[[], ["Beta"]], anchor_boost=.05)


@pytest.mark.parametrize("tag", ["reasoning", "think"])
def test_reasoning_note_keeps_recent_conclusion_and_remaining_slot(tag):
    raw = f"<{tag}>Old search plan.  Director is Beta.\n Still need Beta's spouse.</{tag}><expand>Beta spouse</expand>"
    note = extract_reasoning_note(raw)
    assert note == "Director is Beta. Still need Beta's spouse."
    assert extract_reasoning_note("<expand>query</expand>") == ""
    assert extract_reasoning_note(raw, 0) == ""
    assert len(extract_reasoning_note(raw, 12)) <= 12
    assert extract_reasoning_note("初步计划。导演是 Beta。还需要配偶。") == "导演是 Beta。 还需要配偶。"
    env = _env()
    env._record_tool_history("expand", {"query": "Beta spouse"}, {"observation": "added p_1"}, reasoning_note=note)
    trace, steps = format_action_trace(env._tool_call_history)
    assert trace == f"Step 1: [Note: {note}] <expand> Beta spouse </expand> <result> added p_1 </result>"
    assert steps == 1
    env.config.include_reasoning_note_in_history = False
    env._record_tool_history("verify", {}, {"observation": "insufficient"}, reasoning_note=note)
    assert "reasoning_note" not in env._tool_call_history[-1]


@pytest.mark.parametrize("action", [
    "<prune>p_2, p_3</prune><expand> next hop </expand>",
    '<expand prune="p_2, p_3"> next hop </expand>',
    "<PRUNE>P_2, P_3</PRUNE>\n<EXPAND> next hop </EXPAND>",
])
def test_combined_action_roundtrip_and_single_history_step(action):
    tok = _Tokenizer()
    raw = "<reasoning>Beta found. Need spouse.</reasoning>" + action + "junk <answer>wrong</answer>"
    ids, _, text = postprocess_response(tok, tok.encode(raw), enable_combined_prune_expand=True)
    assert tok.decode(ids) == text
    assert "junk" not in text
    assert parse_combined_prune_and_expand(text) == (["p_2", "p_3"], "next hop")
    env = _env()
    _ingest(env, ["Alpha Beta", "Delta noise", "Echo noise"], [["Alpha", "Beta"], ["Delta"], ["Echo"]])
    result = _ingest(env, ["Beta Gamma", "Delta noise"], [["Beta", "Gamma"], ["Delta"]],
                     query="Beta spouse?", seed_entity="Beta", prune_passage_ids=["p_2", "p_3"],
                     reasoning_note=extract_reasoning_note(raw))
    assert result["new_passage_ids"] == ["p_4"]
    assert result["prune_result"]["removed_passage_ids"] == ["p_2", "p_3"]
    assert len(env._tool_call_history) == 2
    trace, steps = format_action_trace(env._tool_call_history)
    assert steps == 2
    assert "[Note: Beta found. Need spouse.] <prune>" in trace
    assert set(env.get_blocked_passage_hashes()) == set(env.hash_id_to_text)
    assert env._stable_id_to_hash["p_2"] not in env.passage_hashes


def test_combined_parser_preserves_first_action_and_legacy_postprocess():
    tok = _Tokenizer()
    combo = "<prune>p_2</prune><expand> next hop </expand>"
    assert postprocess_response(tok, tok.encode(combo))[2] == "<prune>p_2</prune>"
    assert parse_combined_prune_and_expand("<answer>done</answer>" + combo) is None
    assert parse_combined_prune_and_expand("<prune>p_2</prune> other <expand>q</expand>") is None
    assert parse_combined_prune_and_expand("<prune>p_2</prune><expand> </expand>") is None
    partial = "<prune>p_2</prune><expand>next hop"
    assert parse_combined_prune_and_expand(postprocess_response(tok, tok.encode(partial),
                                                               enable_combined_prune_expand=True)[2]) == (["p_2"], "next hop")


def test_config_resolves_v2_defaults_and_ablation_switches():
    from omegaconf import OmegaConf

    config = resolve_sandgraph_config(OmegaConf.create({"recipe": {"sandgraph": {
        "ppr_question_seed_alpha": "0", "prioritize_frontier_anchors": "false",
        "enable_retrieve_exclude_hashes": "false", "retrieve_anchor_boost": "0",
        "include_reasoning_note_in_history": "false", "max_reasoning_note_chars": "0",
        "enable_combined_prune_expand": "false",
    }}}))
    assert config.ppr_question_seed_alpha == 0
    assert config.retrieve_anchor_boost == 0
    assert config.max_reasoning_note_chars == 0
    assert not any([config.prioritize_frontier_anchors, config.enable_retrieve_exclude_hashes,
                    config.include_reasoning_note_in_history, config.enable_combined_prune_expand])
    env = _env()
    assert 'expand prune="p_i, p_j"' in env.build_policy_observation()["prompt_messages"][0]["content"]
    env.config.enable_combined_prune_expand = False
    assert 'expand prune="p_i, p_j"' not in env.build_policy_observation()["prompt_messages"][0]["content"]


def test_passive_prune_filtered_from_last_tool_and_action_trace():
    from src.pipeline.prompt import format_last_tool

    env = _env()
    _ingest(env, ["Alpha Beta", "Delta noise"], [["Alpha", "Beta"], ["Delta"]])
    env.prune(passage_ids=["p_2"], passive=True)
    last_tool, _ = format_last_tool(env._tool_call_history)
    trace, steps = format_action_trace(env._tool_call_history)
    assert last_tool == "expand"
    assert steps == 1
    assert "removed `p_2`" not in trace


def test_bridge_protection_case_insensitive_and_sentence_scoping():
    env = _env(passive_prune_bridge_protection=True)
    # Lowercase question seed entity 'alpha' vs title-case passage entity 'Alpha'
    env.store_query_ner("Alpha director spouse?", ["alpha"], np.array([_VECTORS["Alpha"]]), _VECTORS["Alpha"])
    passages = [
        RetrievalPassage(compute_mdhash_id("Alpha directed by Beta.", "passage-"), "Alpha directed by Beta.", 1.0, _VECTORS["Alpha"]),
        RetrievalPassage(compute_mdhash_id("Beta married Gamma.", "passage-"), "Beta married Gamma.", 1.0, _VECTORS["Beta"]),
    ]
    ner = PassageNerResult(
        passage_ner={
            passages[0].passage_hash: ["Alpha", "Beta"],
            passages[1].passage_hash: ["Beta", "Gamma"],
        },
        sentence_to_entities={
            "Alpha directed by Beta.": ["Alpha", "Beta"],
            "Beta married Gamma.": ["Beta", "Gamma"],
            "Foreign episode sentence mentioning Alpha.": ["Alpha"],
        },
        entity_emb_by_hash={compute_mdhash_id(e, "entity-"): _VECTORS[e] for e in ("Alpha", "Beta", "Gamma")},
        entity_hash_to_text={compute_mdhash_id(e, "entity-"): e for e in ("Alpha", "Beta", "Gamma")},
        sentence_emb_by_hash={
            compute_mdhash_id("Alpha directed by Beta.", "sentence-"): _VECTORS["Alpha"],
            compute_mdhash_id("Beta married Gamma.", "sentence-"): _VECTORS["Beta"],
            compute_mdhash_id("Foreign episode sentence mentioning Alpha.", "sentence-"): _VECTORS["Gamma"],
        },
    )
    env.apply_expand(passages, ner, "Beta spouse?", ["Beta"], np.array([_VECTORS["Beta"]]), _VECTORS["Beta"])
    # Restore lowercase question seed on _question_ner_key
    env._query_ner_by_query[env._question_ner_key].entities = ["alpha"]
    protected = env._bridge_protected_hashes([passages[1].passage_hash])
    assert passages[0].passage_hash in protected
    assert passages[1].passage_hash in protected
    assert "Foreign episode sentence mentioning Alpha." not in env._global_sentence_to_entities
    # Pruning p_1 removes its sentence from active graph
    env.prune(passage_ids=["p_1"], passive=False)
    sent_hash_p1 = compute_mdhash_id("Alpha directed by Beta.", "sentence-")
    assert sent_hash_p1 not in env._sentence_to_entity_hashes


def test_reasoning_tags_ignore_inner_action_mentions():
    tok = _Tokenizer()
    raw = "<reasoning>I should not <expand>old query</expand> again; I have the answer.</reasoning><answer>Beijing</answer> trailing"
    _, _, segment = postprocess_response(tok, tok.encode(raw))
    assert segment.endswith("</answer>")
    assert "<answer>Beijing</answer>" in segment

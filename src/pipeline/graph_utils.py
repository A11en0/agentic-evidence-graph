"""Stateless graph algorithms (build igraph, PPR, seed/propagation scoring)."""

from __future__ import annotations

import math
import re
from collections import defaultdict

import igraph as ig
import numpy as np

from src.common.hash_utils import compute_mdhash_id
from recipe.sandgraph.config import SandgraphPipelineConfig


def blend_ppr_seed_weights(
    question_weights: np.ndarray, active_weights: np.ndarray, alpha: float,
) -> np.ndarray:
    """Mix independently L1-normalized reset vectors without changing seed mass."""
    def normalize(weights: np.ndarray) -> np.ndarray:
        weights = np.asarray(weights, dtype=np.float64)
        total = np.abs(weights).sum()
        return weights / total if total > 0 else weights.copy()

    alpha = min(1.0, max(0.0, float(alpha)))
    return alpha * normalize(question_weights) + (1.0 - alpha) * normalize(active_weights)


def ppr_vertex_scores(graph: ig.Graph, node_weights: np.ndarray, damping: float) -> np.ndarray:
    reset_prob = np.where(np.isnan(node_weights) | (node_weights < 0), 0, node_weights)
    n = graph.vcount()
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if graph.ecount() == 0:
        return np.asarray(reset_prob, dtype=np.float64).copy()
    reset_sum = float(np.sum(reset_prob))
    if reset_sum <= 0 or not np.isfinite(reset_sum):
        # PRPACK requires sum(reset) > 0; fall back to uniform reset vector
        reset_prob = np.ones(n, dtype=np.float64) / n
    pagerank_scores = graph.personalized_pagerank(
        vertices=range(n),
        damping=damping,
        directed=False,
        weights="weight",
        reset=reset_prob,
        implementation="prpack",
    )
    return np.asarray(pagerank_scores, dtype=np.float64)


def run_ppr(
    graph: ig.Graph,
    passage_node_indices: list[int],
    node_weights: np.ndarray,
    damping: float,
) -> tuple[list[str], list[float]]:
    pagerank_scores = ppr_vertex_scores(graph, node_weights, damping=damping)
    passage_scores = np.array([pagerank_scores[vertex] for vertex in passage_node_indices])
    sorted_score_order = np.argsort(passage_scores)[::-1]
    sorted_passage_scores = passage_scores[sorted_score_order]
    vertex_index_to_name = {v.index: v["name"] for v in graph.vs if "name" in v.attributes()}
    sorted_passage_hash_ids = [vertex_index_to_name[passage_node_indices[i]] for i in sorted_score_order]
    return sorted_passage_hash_ids, sorted_passage_scores.tolist()


def prepare_graph_maps(
    passage_ent: dict[str, list[str]],
    sentence_ent: dict[str, list[str]],
) -> tuple[
    set[str],
    dict[str, set[str]],
    dict[str, list[str]],
    dict[str, list[str]],
]:
    entity_nodes: set[str] = set()
    passage_entities_by_hash: defaultdict[str, set[str]] = defaultdict(set)
    entity_to_sentence_hashes: defaultdict[str, list[str]] = defaultdict(list)
    sentence_to_entity_hashes: defaultdict[str, list[str]] = defaultdict(list)

    for passage_hash_id, entities in passage_ent.items():
        for entity in entities:
            entity_nodes.add(entity)
            passage_entities_by_hash[passage_hash_id].add(entity)

    for sentence_text, entities in sentence_ent.items():
        sentence_hash = compute_mdhash_id(sentence_text, "sentence-")
        for entity_text in entities:
            entity_hash = compute_mdhash_id(entity_text, "entity-")
            if sentence_hash not in entity_to_sentence_hashes[entity_hash]:
                entity_to_sentence_hashes[entity_hash].append(sentence_hash)
            if entity_hash not in sentence_to_entity_hashes[sentence_hash]:
                sentence_to_entity_hashes[sentence_hash].append(entity_hash)

    return (
        entity_nodes,
        dict(passage_entities_by_hash),
        dict(entity_to_sentence_hashes),
        dict(sentence_to_entity_hashes),
    )


def build_passage_entity_igraph(
    passage_hashes: list[str],
    passage_hash_id_to_entities: dict,
    hash_id_to_text: dict[str, str],
) -> tuple[ig.Graph, dict[str, int], list[int], dict[str, str]]:
    entity_hash_to_text: dict[str, str] = {}
    for passage_hash in passage_hashes:
        for entity_text in passage_hash_id_to_entities.get(passage_hash, []):
            entity_hash = compute_mdhash_id(entity_text, "entity-")
            entity_hash_to_text[entity_hash] = entity_text

    node_to_node_stats: dict = defaultdict(dict)
    _add_entity_passage_edges_stats(node_to_node_stats, passage_hash_id_to_entities, hash_id_to_text)

    vertex_names: set[str] = set(passage_hashes) | set(entity_hash_to_text.keys())
    graph = ig.Graph(directed=False)
    node_name_to_vertex_idx: dict[str, int] = {}
    for name in sorted(vertex_names):
        if name in passage_hashes:
            content = hash_id_to_text[name]
        else:
            content = entity_hash_to_text[name]
        graph.add_vertex(name=name, content=content)
        node_name_to_vertex_idx[name] = graph.vcount() - 1

    edges = []
    weights = []
    for src, dst_w in node_to_node_stats.items():
        if src not in node_name_to_vertex_idx:
            continue
        source_vertex = node_name_to_vertex_idx[src]
        for dst, weight in dst_w.items():
            if dst not in node_name_to_vertex_idx or src == dst:
                continue
            dest_vertex = node_name_to_vertex_idx[dst]
            edges.append((source_vertex, dest_vertex))
            weights.append(float(weight))
    if edges:
        graph.add_edges(edges)
        graph.es["weight"] = weights

    passage_node_indices = [
        node_name_to_vertex_idx[passage_hash]
        for passage_hash in passage_hashes
        if passage_hash in node_name_to_vertex_idx
    ]
    return graph, node_name_to_vertex_idx, passage_node_indices, entity_hash_to_text


def _add_entity_passage_edges_stats(
    node_to_node_stats: dict,
    passage_hash_id_to_entities: dict,
    hash_id_to_text: dict[str, str],
) -> None:
    passage_to_entity_count: dict[tuple[str, str], int] = {}
    passage_to_all_score: defaultdict[str, int] = defaultdict(int)
    for passage_hash_id, entities in passage_hash_id_to_entities.items():
        passage = hash_id_to_text[passage_hash_id]
        for entity in entities:
            entity_hash_id = compute_mdhash_id(entity, "entity-")
            count = passage.count(entity)
            passage_to_entity_count[(passage_hash_id, entity_hash_id)] = count
            passage_to_all_score[passage_hash_id] += count
    for (passage_hash_id, entity_hash_id), count in passage_to_entity_count.items():
        denom = passage_to_all_score[passage_hash_id]
        if denom <= 0:
            continue
        node_to_node_stats[passage_hash_id][entity_hash_id] = count / denom


def get_seed_entities(
    entities: list[str],
    entity_embeddings: np.ndarray,
    graph_entity_embeddings: np.ndarray,
    entity_hash_list: list[str],
    entity_hash_to_text: dict[str, str],
) -> tuple[list, list, list, list]:
    query_entities = list(entities)
    query_entity_embeddings = np.asarray(entity_embeddings, dtype=np.float32)
    if query_entity_embeddings.ndim == 1 and len(query_entities) == 1:
        query_entity_embeddings = query_entity_embeddings.reshape(1, -1)
    if not query_entities or query_entity_embeddings.size == 0 or graph_entity_embeddings.shape[0] == 0:
        return [], [], [], []
    similarities = np.dot(graph_entity_embeddings, query_entity_embeddings.T)
    seed_entity_indices = []
    seed_entity_texts = []
    seed_entity_hash_ids = []
    seed_entity_scores = []
    for query_entity_idx in range(len(query_entities)):
        entity_scores = similarities[:, query_entity_idx]
        best_entity_idx = int(np.argmax(entity_scores))
        best_entity_score = float(entity_scores[best_entity_idx])
        best_entity_hash_id = entity_hash_list[best_entity_idx]
        seed_entity_indices.append(best_entity_idx)
        seed_entity_texts.append(entity_hash_to_text.get(best_entity_hash_id, ""))
        seed_entity_hash_ids.append(best_entity_hash_id)
        seed_entity_scores.append(best_entity_score)
    return (
        seed_entity_indices,
        seed_entity_texts,
        seed_entity_hash_ids,
        seed_entity_scores,
    )


def entity_propagation(
    question_embedding: np.ndarray,
    seed_entity_indices,
    seed_entities,
    seed_entity_hash_ids,
    seed_entity_scores,
    *,
    node_name_to_vertex_idx: dict[str, int],
    entity_hash_list: list[str],
    entity_to_sentence_hashes: dict[str, list[str]],
    sentence_to_entity_hashes: dict[str, list[str]],
    sentence_emb_by_hash: dict[str, np.ndarray],
    max_iterations: int,
    iteration_threshold: float,
    top_k_sentence: int,
) -> tuple[np.ndarray, dict]:
    num_v = len(node_name_to_vertex_idx)
    entity_weights = np.zeros(num_v)
    hash_to_idx_local = {h: i for i, h in enumerate(entity_hash_list)}
    actived_entities: dict = {}
    for seed_entity_idx, seed_entity, seed_entity_hash_id, seed_entity_score in zip(
        seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores
    ):
        if seed_entity_hash_id not in node_name_to_vertex_idx:
            continue
        actived_entities[seed_entity_hash_id] = (seed_entity_idx, seed_entity_score, 1)
        entity_weights[node_name_to_vertex_idx[seed_entity_hash_id]] = seed_entity_score
    used_sentence_hash_ids: set[str] = set()
    current_entities = actived_entities.copy()
    iteration = 1
    question_emb = question_embedding.reshape(-1, 1) if len(question_embedding.shape) == 1 else question_embedding
    while len(current_entities) > 0 and iteration < max_iterations:
        new_entities = {}
        for entity_hash_id, (entity_id, entity_score, tier) in current_entities.items():
            if entity_score < iteration_threshold:
                continue
            sentence_hash_ids = [
                sentence_hash
                for sentence_hash in entity_to_sentence_hashes.get(entity_hash_id, [])
                if sentence_hash not in used_sentence_hash_ids
            ]
            if not sentence_hash_ids:
                continue
            sentence_embeddings = np.stack(
                [sentence_emb_by_hash[sentence_hash] for sentence_hash in sentence_hash_ids]
            )
            sentence_similarities = np.dot(sentence_embeddings, question_emb).flatten()
            top_sentence_indices = np.argsort(sentence_similarities)[::-1][:top_k_sentence]
            for top_sentence_index in top_sentence_indices:
                top_sentence_hash_id = sentence_hash_ids[top_sentence_index]
                top_sentence_score = sentence_similarities[top_sentence_index]
                used_sentence_hash_ids.add(top_sentence_hash_id)
                for next_entity_hash_id in sentence_to_entity_hashes.get(top_sentence_hash_id, []):
                    if next_entity_hash_id not in node_name_to_vertex_idx:
                        continue
                    next_entity_score = entity_score * top_sentence_score
                    if next_entity_score < iteration_threshold:
                        continue
                    next_entity_node_idx = node_name_to_vertex_idx[next_entity_hash_id]
                    entity_weights[next_entity_node_idx] += next_entity_score
                    new_entities[next_entity_hash_id] = (
                        hash_to_idx_local.get(next_entity_hash_id, 0),
                        next_entity_score,
                        iteration + 1,
                    )
        actived_entities.update(new_entities)
        current_entities = new_entities.copy()
        iteration += 1
    return entity_weights, actived_entities


def attribute_keyword_overlap(
    question_lower: str,
    passage_text_lower: str,
    attribute_query_keywords: list[str] | tuple[str, ...],
) -> int:
    overlap = 0
    for keyword in attribute_query_keywords:
        if keyword in question_lower and keyword in passage_text_lower:
            overlap += 1
    return overlap


def local_dpr_scores(
    query_embedding: np.ndarray,
    passage_hashes: list[str],
    passage_emb_by_hash: dict[str, np.ndarray],
) -> dict[str, float]:
    """DPR over the local working set only (no full-corpus scan)."""
    if not passage_hashes:
        return {}
    available = [h for h in passage_hashes if h in passage_emb_by_hash]
    if not available:
        return {}
    embeddings = np.stack([passage_emb_by_hash[h] for h in available], axis=0)
    query = np.asarray(query_embedding, dtype=np.float32).reshape(-1, 1)
    sims = np.asarray(np.dot(embeddings, query).flatten(), dtype=np.float64)
    lo, hi = float(np.min(sims)), float(np.max(sims))
    span = hi - lo
    norm_sims = np.ones_like(sims) if span == 0 else (sims - lo) / span
    return {passage_hash: float(norm_sims[i]) for i, passage_hash in enumerate(available)}


def passage_scores_graph(
    question: str,
    question_embedding: np.ndarray,
    actived_entities: dict,
    num_vertices: int,
    active_passage_hashes: list[str],
    *,
    node_name_to_vertex_idx: dict[str, int],
    entity_hash_to_text: dict[str, str],
    hash_id_to_text: dict[str, str],
    passage_emb_by_hash: dict[str, np.ndarray],
    config: SandgraphPipelineConfig,
) -> np.ndarray:
    passage_weights = np.zeros(num_vertices)
    hash_to_dpr = local_dpr_scores(question_embedding, active_passage_hashes, passage_emb_by_hash)
    question_tokens = set(re.findall(r"\w+", question.lower()))
    apply_attribute_boost = config.enable_hybrid_attribute_fallback and any(
        keyword in question_tokens for keyword in config.attribute_query_keywords
    )
    question_lower = question.lower()

    for passage_hash_id, dpr_passage_score in hash_to_dpr.items():
        if passage_hash_id not in node_name_to_vertex_idx:
            continue
        total_entity_bonus = 0.0
        passage_text_lower = hash_id_to_text[passage_hash_id].lower()
        for entity_hash_id, (_entity_id, entity_score, tier) in actived_entities.items():
            if entity_hash_id not in entity_hash_to_text:
                continue
            entity_lower = entity_hash_to_text[entity_hash_id].lower()
            entity_occurrences = passage_text_lower.count(entity_lower)
            if entity_occurrences > 0:
                denom = tier if tier >= 1 else 1
                total_entity_bonus += entity_score * math.log(1 + entity_occurrences) / denom
        passage_score = config.passage_ratio * dpr_passage_score + math.log(1 + total_entity_bonus)
        if apply_attribute_boost:
            overlap = attribute_keyword_overlap(
                question_lower, passage_text_lower, config.attribute_query_keywords
            )
            if overlap > 0:
                passage_score += config.attribute_keyword_boost * math.log(1 + overlap)
        passage_node_idx = node_name_to_vertex_idx[passage_hash_id]
        passage_weights[passage_node_idx] = passage_score * config.passage_node_weight
    return passage_weights


def compute_ppr_node_weights(
    *,
    graph: ig.Graph,
    query: str,
    query_embedding: np.ndarray,
    entities: list[str],
    entity_embeddings: np.ndarray,
    entity_hash_list: list[str],
    graph_entity_embeddings: np.ndarray,
    entity_hash_to_text: dict[str, str],
    node_name_to_vertex_idx: dict[str, int],
    entity_to_sentence_hashes: dict[str, list[str]],
    sentence_to_entity_hashes: dict[str, list[str]],
    sentence_emb_by_hash: dict[str, np.ndarray],
    passage_hash_to_entities: dict[str, list[str]],
    hash_id_to_text: dict[str, str],
    passage_emb_by_hash: dict[str, np.ndarray],
    config: SandgraphPipelineConfig,
) -> np.ndarray:
    """Build PPR reset weights from a resolved query seed."""
    n = graph.vcount()
    query_embedding = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    seed_indices, seed_texts, seed_hash_ids, seed_scores = get_seed_entities(
        entities,
        entity_embeddings,
        graph_entity_embeddings,
        entity_hash_list,
        entity_hash_to_text,
    )
    if len(seed_indices) == 0:
        entity_weights = np.zeros(n, dtype=np.float64)
        actived_entities: dict = {}
    else:
        entity_weights, actived_entities = entity_propagation(
            query_embedding,
            seed_indices,
            seed_texts,
            seed_hash_ids,
            seed_scores,
            node_name_to_vertex_idx=node_name_to_vertex_idx,
            entity_hash_list=entity_hash_list,
            entity_to_sentence_hashes=entity_to_sentence_hashes,
            sentence_to_entity_hashes=sentence_to_entity_hashes,
            sentence_emb_by_hash=sentence_emb_by_hash,
            max_iterations=int(config.max_iterations),
            iteration_threshold=float(config.iteration_threshold),
            top_k_sentence=int(config.top_k_sentence),
        )
    passage_weights = passage_scores_graph(
        query,
        query_embedding,
        actived_entities,
        n,
        list(passage_hash_to_entities.keys()),
        node_name_to_vertex_idx=node_name_to_vertex_idx,
        entity_hash_to_text=entity_hash_to_text,
        hash_id_to_text=hash_id_to_text,
        passage_emb_by_hash=passage_emb_by_hash,
        config=config,
    )
    return np.asarray(entity_weights, dtype=np.float64) + np.asarray(passage_weights, dtype=np.float64)

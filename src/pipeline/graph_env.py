"""Per-question episode state: working graph, tools, and observation rendering."""

from __future__ import annotations

import os
import time
from collections import defaultdict
from typing import Any

import igraph as ig
import numpy as np

from src.common.hash_utils import compute_mdhash_id
from recipe.sandgraph.config import SandgraphPipelineConfig
from src.pipeline.env_timing import record_env_phase
from src.pipeline.graph_types import PassageNerResult, QueryNerResult
from src.common.retrieval_http_client import RetrievalPassage
from src.pipeline import graph_utils
from src.common.prompt_budget import get_prompt_ids
from src.pipeline.prompt import (
    assemble_policy_observation,
    build_verify_prompt,
    format_action_trace,
    normalize_question,
    parse_verify_generation,
    render_graph_state_text,
)


class LocalGraphEnv:
    """Single owner of episode graph state + agent tool API."""

    def __init__(
        self,
        config: SandgraphPipelineConfig,
        question: str,
    ) -> None:
        self.config = config
        self.question = question

        # Active working set (hashes currently in the graph).
        self.passage_hashes: list[str] = []
        # Passages removed by prune are never re-added this episode.
        self._excluded_passage_hashes: set[str] = set()

        # Episode-local passage text (kept after prune for history/reward).
        self.hash_id_to_text: dict[str, str] = {}
        self._passage_ner: dict[str, list[str]] = {}
        self._passage_sentence_to_entities: dict[str, dict[str, list[str]]] = {}
        self._global_sentence_to_entities: dict[str, list[str]] = {}
        self._entity_emb_by_hash: dict[str, np.ndarray] = {}
        self._entity_hash_to_text_stored: dict[str, str] = {}
        self._passage_emb_by_hash: dict[str, np.ndarray] = {}
        self._sentence_emb_by_hash: dict[str, np.ndarray] = {}

        # Runtime igraph (rebuilt by sync_graph).
        self.graph: ig.Graph | None = None
        self.node_name_to_vertex_idx: dict[str, int] = {}
        self.passage_node_indices: list[int] = []
        self.entity_hash_to_text: dict[str, str] = {}
        self.passage_hash_to_entities: dict[str, list[str]] = {}
        self._entity_hash_list: list[str] = []
        self._entity_embeddings: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._entity_to_sentence_hashes: dict[str, list[str]] = {}
        self._sentence_to_entity_hashes: dict[str, list[str]] = {}

        # Query NER for PPR.
        self._query_ner_by_query: dict[str, QueryNerResult] = {}
        self._active_query_ner_key: str | None = None
        self._question_ner_key: str | None = None

        # Stable LLM-facing passage ids (``p_1``, ``p_2``, …).
        self._next_passage_id: int = 1
        self._hash_to_stable_id: dict[str, str] = {}
        self._stable_id_to_hash: dict[str, str] = {}

        # Tool audit trail.
        self._tool_call_history: list[dict[str, Any]] = []

        # Early termination and satiation gating state.
        self.is_satiated: bool = False
        self.consecutive_no_new_entities: int = 0

    def store_query_ner(
        self,
        query: str,
        entities: list[str],
        entity_embeddings: np.ndarray,
        query_embedding: np.ndarray,
    ) -> None:
        """Pack NER/embeddings into ``QueryNerResult`` and mark as the active PPR seed."""
        key = str(query).strip()
        self._query_ner_by_query[key] = QueryNerResult(
            query=key,
            entities=list(entities),
            entity_embeddings=np.asarray(entity_embeddings, dtype=np.float32),
            query_embedding=np.asarray(query_embedding, dtype=np.float32).reshape(-1),
        )
        if self._question_ner_key is None or normalize_question(query) == normalize_question(self.question):
            self._question_ner_key = key
        self._active_query_ner_key = key

    def sync_graph(self, passage_hashes: list[str] | None = None) -> list[str]:
        """Rebuild igraph from persisted NER/embedding state."""
        hashes = list(passage_hashes if passage_hashes is not None else self.passage_hashes)
        working = [h for h in hashes if h in self._passage_ner]
        if not working:
            self.graph = None
            self.node_name_to_vertex_idx = {}
            self.passage_node_indices = []
            self.entity_hash_to_text = {}
            self.passage_hash_to_entities = {}
            self._entity_hash_list = []
            self._entity_embeddings = np.zeros((0, 0), dtype=np.float32)
            self._entity_to_sentence_hashes = {}
            self._sentence_to_entity_hashes = {}
            return []

        passage_ent = {h: list(self._passage_ner[h]) for h in working}
        active_entity_set: set[str] = set()
        for entities in passage_ent.values():
            active_entity_set.update(entities)
        if not any(self._passage_sentence_to_entities.get(h) for h in working) and self._global_sentence_to_entities:
            # Compatibility with synthetic environments that seed the global map directly.
            sentence_ent = {
                sentence: list(entities)
                for sentence, entities in self._global_sentence_to_entities.items()
                if any(entity in active_entity_set for entity in entities)
            }
        else:
            sentence_ent: dict[str, list[str]] = {}
            for h in working:
                for sentence, entities in self._passage_sentence_to_entities.get(h, {}).items():
                    filtered = [e for e in entities if e in active_entity_set]
                    if not filtered:
                        continue
                    if sentence not in sentence_ent:
                        sentence_ent[sentence] = list(filtered)
                    else:
                        merged = sentence_ent[sentence]
                        for entity in filtered:
                            if entity not in merged:
                                merged.append(entity)

        (
            entity_nodes,
            passage_entities_by_hash,
            entity_to_sentence_hashes,
            sentence_to_entity_hashes,
        ) = graph_utils.prepare_graph_maps(passage_ent, sentence_ent)

        entity_hash_list = sorted(compute_mdhash_id(text, "entity-") for text in entity_nodes)
        if entity_hash_list:
            entity_embeddings = np.stack(
                [self._entity_emb_by_hash[entity_hash] for entity_hash in entity_hash_list],
                axis=0,
            )
        else:
            entity_embeddings = np.zeros((0, 0), dtype=np.float32)

        entity_hash_to_text = {
            entity_hash: self._entity_hash_to_text_stored[entity_hash] for entity_hash in entity_hash_list
        }

        t0 = time.perf_counter()
        graph, node_name_to_vertex_idx, passage_node_indices, graph_entity_hash_to_text = (
            graph_utils.build_passage_entity_igraph(
                working, passage_entities_by_hash, self.hash_id_to_text
            )
        )
        record_env_phase("sync_graph", time.perf_counter() - t0)
        entity_hash_to_text.update(graph_entity_hash_to_text)

        self.graph = graph
        self.node_name_to_vertex_idx = node_name_to_vertex_idx
        self.passage_node_indices = passage_node_indices
        self.entity_hash_to_text = dict(entity_hash_to_text)
        self.passage_hash_to_entities = {
            passage_hash: sorted(list(passage_entities_by_hash.get(passage_hash, [])))
            for passage_hash in working
        }
        self._entity_hash_list = list(entity_hash_list)
        self._entity_embeddings = entity_embeddings
        self._entity_to_sentence_hashes = entity_to_sentence_hashes
        self._sentence_to_entity_hashes = sentence_to_entity_hashes
        return working

    def ppr_node_weights(self) -> np.ndarray:
        if self.graph is None:
            return np.zeros(0, dtype=np.float64)
        seed = self._query_ner_by_query.get(self._active_query_ner_key)
        if seed is None:
            return np.zeros(self.graph.vcount(), dtype=np.float64)
        active_weights = self._seed_node_weights(seed)
        alpha = float(getattr(self.config, "ppr_question_seed_alpha", 0.6))
        question_seed = self._query_ner_by_query.get(self._question_ner_key)
        if alpha > 0 and question_seed is not None and self._question_ner_key != self._active_query_ner_key:
            return graph_utils.blend_ppr_seed_weights(
                self._seed_node_weights(question_seed), active_weights, alpha,
            )
        return active_weights

    def _seed_node_weights(self, seed: QueryNerResult) -> np.ndarray:
        return graph_utils.compute_ppr_node_weights(
            graph=self.graph,
            query=seed.query,
            query_embedding=seed.query_embedding,
            entities=seed.entities,
            entity_embeddings=seed.entity_embeddings,
            entity_hash_list=self._entity_hash_list,
            graph_entity_embeddings=self._entity_embeddings,
            entity_hash_to_text=self.entity_hash_to_text,
            node_name_to_vertex_idx=self.node_name_to_vertex_idx,
            entity_to_sentence_hashes=self._entity_to_sentence_hashes,
            sentence_to_entity_hashes=self._sentence_to_entity_hashes,
            sentence_emb_by_hash=self._sentence_emb_by_hash,
            passage_hash_to_entities=self.passage_hash_to_entities,
            hash_id_to_text=self.hash_id_to_text,
            passage_emb_by_hash=self._passage_emb_by_hash,
            config=self.config,
        )

    def pagerank_scores(self, node_weights: np.ndarray) -> np.ndarray:
        if self.graph is None:
            return np.zeros(0, dtype=np.float64)
        return graph_utils.ppr_vertex_scores(self.graph, node_weights, damping=self.config.damping)

    def _ensure_stable_id(self, passage_hash: str) -> str:
        if passage_hash in self._hash_to_stable_id:
            return self._hash_to_stable_id[passage_hash]
        stable_passage_id = f"p_{self._next_passage_id}"
        self._next_passage_id += 1
        self._hash_to_stable_id[passage_hash] = stable_passage_id
        self._stable_id_to_hash[stable_passage_id] = passage_hash
        return stable_passage_id

    @staticmethod
    def _passage_ids_text(ids: list[str] | None) -> str:
        if not ids:
            return "(none)"
        return ", ".join(f"`{pid}`" for pid in ids)

    @classmethod
    def _format_action(cls, tool: str, arguments: dict[str, Any] | None) -> str:
        """Pre-render Action History tool tag at execution time."""
        args = dict(arguments or {})
        if tool == "expand":
            query = str(args.get("query") or "").strip()
            action = f"<expand> {query} </expand>" if query else "<expand></expand>"
            if args.get("prune_passage_ids"):
                action = f"<prune> {cls._passage_ids_text(args['prune_passage_ids'])} </prune>" + action
            return action
        if tool == "prune":
            return f"<prune> {cls._passage_ids_text(args.get('passage_ids'))} </prune>"
        if tool == "verify":
            return "<verify></verify>"
        if tool == "answer":
            ans = str(args.get("final_answer") or args.get("answer") or "").strip()
            return f"<answer> {ans} </answer>" if ans else "<answer></answer>"
        if tool == "invalid":
            return "invalid"
        return tool

    def _record_tool_history(
        self,
        tool: str,
        arguments: dict[str, Any],
        result_summary: dict[str, Any],
        passive: bool = False,
        reasoning_note: str | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "tool": tool,
            "arguments": arguments,
            "action": self._format_action(tool, arguments),
            "result": result_summary,
        }
        if reasoning_note and self.config.include_reasoning_note_in_history:
            note = " ".join(reasoning_note.split())[: self.config.max_reasoning_note_chars]
            if note:
                entry["reasoning_note"] = note
        if passive:
            entry["passive"] = True
        self._tool_call_history.append(entry)

    def format_graph_state(
        self,
        *,
        include_prune_candidates: bool = True,
    ) -> tuple[str, list[dict[str, Any]], list[str]]:
        """Rank passages by PPR; return ``(graph_text, passages, ppr_anchor_content_ids)``."""
        t0 = time.perf_counter()
        pagerank_scores = self.pagerank_scores(self.ppr_node_weights())

        pairs: list[tuple[str, float, int]] = [
            (passage_hash, float(pagerank_scores[self.passage_node_indices[index]]), index)
            for index, passage_hash in enumerate(self.passage_hashes)
        ]
        pairs.sort(key=lambda pair: (-pair[1], pair[2]))

        passages: list[dict[str, Any]] = []
        for passage_hash, passage_score, _ in pairs:
            stable_passage_id = self._hash_to_stable_id[passage_hash]
            body = str(self.hash_id_to_text[passage_hash]).strip()
            passages.append(
                {
                    "passage_id": stable_passage_id,
                    "passage_hash": passage_hash,
                    "score": round(passage_score, 6),
                    "passage": body,
                }
            )

        all_anchor_entities = self._rank_anchor_entities(pagerank_scores)[
            : max(1, int(self.config.anchor_entities_top_k))
        ]

        expand_top_k = max(1, int(self.config.obs_expand_anchor_top_k))
        expand_anchors = passages[:expand_top_k]
        prune_k = max(0, int(self.config.obs_prune_bottom_k))
        prune_rows = list(reversed(passages[expand_top_k:]))[:prune_k]
        anchor_cap = max(1, int(self.config.obs_anchor_entities_top_k))

        graph_text = render_graph_state_text(
            passages,
            expand_anchors=expand_anchors,
            all_anchor_entities=all_anchor_entities,
            prune_rows=prune_rows,
            include_prune_candidates=include_prune_candidates,
            anchor_cap=anchor_cap,
        )
        # Episode-local passage hashes (same keys as ``hash_id_to_text`` / emb stores).
        ppr_anchor_content_ids = [row["passage_hash"] for row in expand_anchors]
        record_env_phase("observation", time.perf_counter() - t0)
        return graph_text, passages, ppr_anchor_content_ids

    def get_blocked_passage_hashes(self) -> list[str]:
        return sorted(set(self.passage_hashes) | self._excluded_passage_hashes)

    def get_top_frontier_entities(self, limit: int = 5) -> list[str]:
        if limit <= 0:
            return []
        ranked = self._rank_anchor_entities(self.pagerank_scores(self.ppr_node_weights()))
        frontier = [row for row in ranked if row["is_frontier"]]
        frontier.sort(key=lambda row: (-float(row["score"]), row["entity"].casefold()))
        return [row["entity"] for row in frontier[:limit]]

    def _rank_anchor_entities(self, pagerank_scores: np.ndarray) -> list[dict[str, Any]]:
        entity_passage_links: defaultdict[str, set[str]] = defaultdict(set)
        entity_scores: dict[str, float] = {}
        for passage_hash in self.passage_hashes:
            stable_passage_id = self._hash_to_stable_id[passage_hash]
            for surface in self.passage_hash_to_entities.get(passage_hash, []):
                entity_passage_links[surface].add(stable_passage_id)
                entity_hash_id = compute_mdhash_id(surface, "entity-")
                entity_scores[surface] = max(
                    entity_scores.get(surface, 0.0),
                    float(pagerank_scores[self.node_name_to_vertex_idx[entity_hash_id]]),
                )

        known_queries = [self.question] + [
            str(entry["arguments"].get("query", ""))
            for entry in self._tool_call_history if entry["tool"] == "expand"
        ] + list(self._query_ner_by_query)
        known_surfaces = [" ".join(text.casefold().split()) for text in known_queries]
        known_entities = {
            " ".join(entity.casefold().split())
            for seed in self._query_ner_by_query.values() for entity in seed.entities
        }
        all_anchor_entities: list[dict[str, Any]] = [
            {
                "entity": surface,
                "is_frontier": (
                    " ".join(surface.casefold().split()) not in known_entities
                    and not any(" ".join(surface.casefold().split()) in text for text in known_surfaces)
                ),
                "score": round(float(entity_scores[surface]), 4),
                "linked_passage_ids": sorted(linked_ids, key=lambda s: int(s[2:])),
            }
            for surface, linked_ids in entity_passage_links.items()
        ]
        all_anchor_entities.sort(
            key=lambda row: (
                not row["is_frontier"] if self.config.prioritize_frontier_anchors else False,
                -float(row["score"]), str(row["entity"]).casefold(),
            )
        )
        return all_anchor_entities

    def build_policy_observation(
        self,
        max_prompt_length: int | None = None,
        tokenizer: Any | None = None,
        apply_chat_template_kwargs: dict[str, Any] | None = None,
        final_turn: bool = False,
    ) -> dict[str, Any]:
        """Render Graph State + history into a policy observation (optionally fit budget)."""
        if max_prompt_length is not None and tokenizer is not None:
            return self._passive_prune_to_fit_prompt(
                max_prompt_length=int(max_prompt_length),
                tokenizer=tokenizer,
                apply_chat_template_kwargs=apply_chat_template_kwargs,
                final_turn=final_turn,
            )
        graph_text, passages, ppr_ids = self.format_graph_state()
        return assemble_policy_observation(
            self.question,
            graph_text,
            passages,
            ppr_ids,
            self._tool_call_history,
            enable_combined_prune_expand=self.config.enable_combined_prune_expand,
            final_turn=final_turn,
        )

    def _bridge_protected_hashes(self, anchor_hashes: list[str]) -> set[str]:
        """Passages on deterministic question-entity-to-anchor paths."""
        from collections import deque

        active = set(self.passage_hashes)
        targets = sorted(active.intersection(anchor_hashes))
        protected = set(targets)
        adjacency: dict[tuple[str, str], set[tuple[str, str]]] = {}

        for passage_hash in sorted(active):
            passage_node = ("p", passage_hash)
            adjacency.setdefault(passage_node, set())
            for entity in self.passage_hash_to_entities.get(passage_hash, []):
                norm_ent = " ".join(str(entity).casefold().split())
                if not norm_ent:
                    continue
                entity_node = ("e", norm_ent)
                adjacency.setdefault(entity_node, set()).add(passage_node)
                adjacency[passage_node].add(entity_node)

        seed = self._query_ner_by_query.get(self._question_ner_key) if self._question_ner_key else None
        seed_entities = {
            " ".join(str(entity).casefold().split())
            for entity in (seed.entities if seed is not None else [])
            if str(entity).strip()
        }
        for norm_ent in sorted(seed_entities):
            root = ("e", norm_ent)
            if root not in adjacency:
                continue

            parent: dict[tuple[str, str], tuple[str, str] | None] = {root: None}
            queue = deque([root])
            while queue:
                node = queue.popleft()
                for neighbor in sorted(adjacency[node]):
                    if neighbor not in parent:
                        parent[neighbor] = node
                        queue.append(neighbor)

            for passage_hash in targets:
                node: tuple[str, str] | None = ("p", passage_hash)
                while node is not None and node in parent:
                    if node[0] == "p":
                        protected.add(node[1])
                    node = parent[node]

        return protected

    def _passive_prune_to_fit_prompt(
        self,
        *,
        max_prompt_length: int,
        tokenizer: Any,
        apply_chat_template_kwargs: dict[str, Any] | None,
        final_turn: bool = False,
    ) -> dict[str, Any]:
        """Passive-prune lowest-PPR passages until prompt tokens fit ``max_prompt_length``."""
        template_kwargs = dict(apply_chat_template_kwargs or {})

        def _assemble() -> tuple[dict[str, Any], int]:
            graph_text, passages, ppr_ids = self.format_graph_state()
            obs = assemble_policy_observation(
                self.question,
                graph_text,
                passages,
                ppr_ids,
                self._tool_call_history,
                enable_combined_prune_expand=self.config.enable_combined_prune_expand,
                final_turn=final_turn,
            )
            # Unpack template kwargs (including enable_thinking=False) so fit matches rollout.
            n_tokens = len(get_prompt_ids(tokenizer, list(obs["prompt_messages"]), **template_kwargs))
            return obs, n_tokens

        obs, n_tokens = _assemble()
        if n_tokens <= max_prompt_length or not obs["passages"]:
            return obs

        protected = (
            self._bridge_protected_hashes(obs["ppr_anchor_content_ids"])
            if getattr(self.config, "passive_prune_bridge_protection", False)
            else set()
        )

        while n_tokens > max_prompt_length and obs["passages"]:
            candidates = [
                row for row in obs["passages"] if row["passage_hash"] not in protected
            ]
            if not candidates:
                candidates = obs["passages"]
            victim = min(
                candidates,
                key=lambda row: (float(row["score"]), -int(row["passage_id"][2:])),
            )
            self.prune(passage_ids=[victim["passage_id"]], passive=True)
            obs, n_tokens = _assemble()

        return obs

    def apply_expand(
        self,
        passages: list[RetrievalPassage],
        passage_ner: PassageNerResult,
        query: str,
        entities: list[str],
        entity_embeddings: np.ndarray,
        query_embedding: np.ndarray,
        prune_passage_ids: list[str] | None = None,
        reasoning_note: str | None = None,
        prune_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Filter duplicates/pruned hits, store text+emb+NER, sync graph, record history."""
        if prune_passage_ids and prune_result is None:
            prune_result = self.prune(passage_ids=prune_passage_ids, passive=False, record_history=False)
        query = " ".join(str(query or "").strip().split())
        self.store_query_ner(query, entities, entity_embeddings, query_embedding)

        preexisting = set(self.passage_hashes)
        blocked = preexisting | set(self._excluded_passage_hashes)
        accepted_new: list[str] = []

        t0 = time.perf_counter()
        for passage in passages:
            passage_hash = passage.passage_hash
            self.hash_id_to_text[passage_hash] = str(passage.text)
            if passage_hash in blocked or passage_hash in accepted_new:
                continue

            self._ensure_stable_id(passage_hash)
            if passage_hash not in self._passage_emb_by_hash:
                vector = np.asarray(passage.embedding, dtype=np.float32).reshape(-1)
                if vector.size == 0 or not np.isfinite(vector).all():
                    raise ValueError(f"invalid passage vector for {passage_hash}")
                self._passage_emb_by_hash[passage_hash] = vector

            ner_entities = list(passage_ner.passage_ner.get(passage_hash) or [])
            self._passage_ner[passage_hash] = ner_entities
            accepted_new.append(passage_hash)

        if accepted_new:
            scoped_sentences = getattr(passage_ner, "passage_sentence_to_entities", None)
            for h in accepted_new:
                if scoped_sentences is not None:
                    local_sentences = scoped_sentences.get(h, {})
                else:
                    # Only legacy synthetic fixtures infer ownership from aggregate sentences.
                    normalized_text = " ".join(self.hash_id_to_text[h].split())
                    local_sentences = {
                        sentence: entities
                        for sentence, entities in passage_ner.sentence_to_entities.items()
                        if sentence.strip() and " ".join(sentence.split()) in normalized_text
                    }
                passage_entities = set(self._passage_ner[h])
                self._passage_sentence_to_entities[h] = {
                    sentence: [e for e in entities if e in passage_entities]
                    for sentence, entities in local_sentences.items()
                }
            for entity_hash, embedding in passage_ner.entity_emb_by_hash.items():
                self._entity_emb_by_hash.setdefault(entity_hash, embedding)
            for entity_hash, text in passage_ner.entity_hash_to_text.items():
                self._entity_hash_to_text_stored.setdefault(entity_hash, text)
            for sentence_hash, embedding in passage_ner.sentence_emb_by_hash.items():
                self._sentence_emb_by_hash.setdefault(sentence_hash, embedding)
            record_env_phase("ingest_merge", time.perf_counter() - t0)

            self.passage_hashes = list(dict.fromkeys(self.passage_hashes + accepted_new))
            self.sync_graph(self.passage_hashes)

        new_ids = [self._hash_to_stable_id[h] for h in accepted_new]
        result: dict[str, Any] = {
            "ok": True,
            "new_passage_ids": new_ids,
            "retrieval_passage_embeddings": [
                np.asarray(
                    self._passage_emb_by_hash[self._stable_id_to_hash[sid]],
                    dtype=np.float32,
                ).reshape(-1).tolist()
                for sid in new_ids
            ],
            "retrieval_passage_entities": [
                list(self._passage_ner[self._stable_id_to_hash[sid]]) for sid in new_ids
            ],
        }

        # Calculate max cosine similarity between query embedding and retrieved passages.
        max_sim = 0.0
        q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 1e-8 and passages:
            for p in passages:
                p_vec = np.asarray(p.embedding, dtype=np.float32).reshape(-1)
                p_norm = float(np.linalg.norm(p_vec))
                if p_norm > 1e-8:
                    sim = float(np.dot(q_vec, p_vec) / (q_norm * p_norm))
                    if sim > max_sim:
                        max_sim = sim

        if len(accepted_new) == 0:
            self.consecutive_no_new_entities += 1
        else:
            self.consecutive_no_new_entities = 0

        satiation_gating = os.getenv("SANDGRAPH_SATIATION_GATING", "0").lower() in ("1", "true", "yes")
        if satiation_gating and (max_sim > 0.85 or self.consecutive_no_new_entities >= 1):
            self.is_satiated = True

        result["is_satiated"] = self.is_satiated
        result["max_retrieval_similarity"] = max_sim

        if not new_ids:
            had_already = any(p.passage_hash in preexisting for p in passages)
            result["retrieval_outcome"] = "duplicate" if had_already else "empty"
            result["observation"] = "duplicate"
        else:
            result["observation"] = f"added {self._passage_ids_text(new_ids)}"

        arguments: dict[str, Any] = {"query": query}
        if prune_passage_ids:
            arguments["prune_passage_ids"] = list(prune_passage_ids)
            result["prune_result"] = prune_result
        self._record_tool_history("expand", arguments, result, reasoning_note=reasoning_note)
        return result

    def is_query_satiated(self, query: str) -> bool:
        """Check whether a proposed expand query is redundant/satiated relative to tool history."""
        from difflib import SequenceMatcher

        q_norm = " ".join(str(query or "").strip().lower().split())
        prev_queries = [
            " ".join(str(entry.get("arguments", {}).get("query") or "").strip().lower().split())
            for entry in self._tool_call_history
            if entry.get("tool") == "expand"
            and entry.get("result", {}).get("ok")
            and not entry.get("result", {}).get("search_skipped_satiated")
        ]
        prev_queries = [pq for pq in prev_queries if pq]
        if q_norm and any(SequenceMatcher(None, q_norm, pq).ratio() >= 0.82 for pq in prev_queries):
            return True
        if os.getenv("SANDGRAPH_SATIATION_STRICT", "0").lower() in ("1", "true", "yes"):
            return bool(self.is_satiated)
        return bool(self.is_satiated and len(prev_queries) >= 2)

    def prune(
        self,
        passage_ids: list[str] | None = None,
        passive: bool = False,
        reasoning_note: str | None = None,
        record_history: bool = True,
    ) -> dict[str, Any]:
        """Remove passages by stable ``p_n`` ids from the current graph."""

        def _normalize_passage_id(raw: Any) -> str | None:
            s = str(raw or "").strip()
            if len(s) < 3 or s[0] not in "pP" or s[1] != "_" or not s[2:].isdigit():
                return None
            return f"p_{int(s[2:])}"

        passage_ids = list(passage_ids or [])
        active_hashes = set(self.passage_hashes)
        removed_hashes: set[str] = set()
        removed_passage_ids: list[str] = []
        for raw in passage_ids:
            pid = _normalize_passage_id(raw)
            if not pid:
                continue
            passage_hash = self._stable_id_to_hash.get(pid)
            if passage_hash is None or passage_hash not in active_hashes or passage_hash in removed_hashes:
                continue
            removed_hashes.add(passage_hash)
            removed_passage_ids.append(pid)

        if not removed_hashes:
            err = "no matching passage_ids in graph"
            result = {"ok": False, "error": err, "observation": err}
            if record_history:
                self._record_tool_history("prune", {"passage_ids": passage_ids}, result,
                                          passive=bool(passive), reasoning_note=reasoning_note)
            return result

        self._excluded_passage_hashes.update(removed_hashes)
        self.passage_hashes = [h for h in self.passage_hashes if h not in removed_hashes]
        t0 = time.perf_counter()
        self.sync_graph(self.passage_hashes)
        record_env_phase("prune_apply", time.perf_counter() - t0)

        result: dict[str, Any] = {
            "ok": True,
            "removed_passage_ids": removed_passage_ids,
            "observation": f"removed {self._passage_ids_text(removed_passage_ids)}",
        }
        if record_history:
            self._record_tool_history(
                "prune", {"passage_ids": removed_passage_ids}, result,
                passive=bool(passive), reasoning_note=reasoning_note,
            )
        return result

    def answer(self, final_answer: str | None = None, reasoning_note: str | None = None) -> dict[str, Any]:
        pred = (final_answer or "").strip()
        summary = {"ok": True, "pred_answer": pred, "observation": "ok"}
        self._record_tool_history(
            "answer",
            {"final_answer": pred} if pred else {},
            summary,
            reasoning_note=reasoning_note,
        )
        return summary

    async def verify(
        self,
        *,
        llm_client: Any,
        tokenizer: Any,
        sampling_params: dict[str, Any],
        max_response_length: int,
        request_id: str,
        apply_chat_template_kwargs: dict[str, Any] | None = None,
        reasoning_note: str | None = None,
    ) -> dict[str, Any]:
        """Judge tool: render graph → same-model LLM → record status into tool history.

        Uses ``self.question``. ``llm_client`` / ``tokenizer`` are injected per call.
        Returns prompt/token fields for optional traj logging.
        """
        graph_state, _, _ = self.format_graph_state(include_prune_candidates=False)
        action_trace, step_count = format_action_trace(
            self._tool_call_history,
            skip_invalid=True,
        )
        verify_prompt = build_verify_prompt(
            self.question,
            graph_state,
            action_trace=action_trace,
            step_count=int(step_count),
        )
        messages = [{"role": "user", "content": verify_prompt}]
        template_kwargs = dict(apply_chat_template_kwargs or {})
        prompt_ids = get_prompt_ids(tokenizer, messages, **template_kwargs)
        output = await llm_client.generate(
            request_id=request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
        )
        token_ids = list(output.token_ids or [])[: int(max_response_length)]
        parsed = parse_verify_generation(tokenizer.decode(token_ids, skip_special_tokens=True))
        status = str(parsed["status"]).strip().lower()
        reason = str(parsed["reason"]).strip()
        observation = f"{status}: {reason}" if reason else status
        self._record_tool_history(
            "verify",
            {},
            {"ok": True, "status": status, "reason": reason, "observation": observation},
            reasoning_note=reasoning_note,
        )

        return {
            "ok": True,
            "status": status,
            "reason": reason,
            "verify_prompt": verify_prompt,
            "prompt_ids": prompt_ids,
            "token_ids": token_ids,
        }

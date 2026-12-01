"""Batch embed + NER executor: retrieve → NER → encode."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.common.hash_utils import compute_mdhash_id
from recipe.sandgraph.config import SandgraphPipelineConfig
from src.pipeline.env_timing import record_env_phase
from src.pipeline.graph_types import PassageNerResult, QueryNerResult
from src.common.retrieval_http_client import RetrievalPassage, RetrievalHttpClient


class EmbedNerBatchExecutor:
    """Process-shared retrieve / NER / encode before ``apply_expand`` or query warm."""

    def __init__(
        self,
        config: SandgraphPipelineConfig,
        retrieval_client: RetrievalHttpClient,
        ner_client: object,
    ) -> None:
        self.config = config
        self.retrieval_client = retrieval_client
        self.ner_client = ner_client

    def retrieve_ner_encode(
        self,
        queries: list[str],
        topk: int,
        **retrieval_kwargs: Any,
    ) -> tuple[list[list[RetrievalPassage]], PassageNerResult, list[QueryNerResult]]:
        """Retrieve → passage NER → query NER for a batch of expand queries.

        Returns ``(passages, passage_ner, query_ners)`` aligned 1:1 with ``queries``
        (``passage_ner`` is shared across the batch; ingest scopes by passage hash).
        """
        if not queries:
            return [], PassageNerResult(), []
        query_embeddings = self._stage_embed_queries(queries)
        query_ners = self._stage_query_ner(queries, query_embeddings)
        passages = self._stage_retrieve(queries, topk, **retrieval_kwargs)
        passage_ner = self._stage_passage_ner(passages)
        return passages, passage_ner, query_ners

    def encode_questions(self, questions: list[str]) -> list[QueryNerResult]:
        """Batch question NER + entity/query encode (no retrieve / passage NER).

        Results aligned 1:1 with ``questions``. Duplicate texts are NER'd once.
        """
        if not questions:
            return []
        query_embeddings = self._stage_embed_queries(questions)
        return self._stage_query_ner(questions, query_embeddings)

    def _stage_embed_queries(self, queries: list[str]) -> np.ndarray:
        t0 = time.perf_counter()
        vectors = self.config.embedding_model.encode_queries(
            [str(q) for q in queries],
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=self.config.embedding_batch_size,
        )
        embeddings = np.asarray(vectors, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        record_env_phase("embed_query", time.perf_counter() - t0)
        return embeddings

    def _stage_retrieve(self, queries: list[str], topk: int, **retrieval_kwargs: Any) -> list[list[RetrievalPassage]]:
        t0 = time.perf_counter()
        passages = self.retrieval_client.retrieve_batch(queries, topk, **retrieval_kwargs)
        record_env_phase("retrieval", time.perf_counter() - t0)
        return passages

    def _stage_passage_ner(self, passages: list[list[RetrievalPassage]]) -> PassageNerResult:
        """NER + encode unique passages across the batch."""
        result = PassageNerResult()
        passage_texts: dict[str, str] = {}
        for query_passages in passages:
            for passage in query_passages:
                passage_texts.setdefault(passage.passage_hash, str(passage.text))
        if not passage_texts:
            return result

        t0 = time.perf_counter()
        scoped_ner = getattr(self.ner_client, "batch_ner_with_sentences", None)
        if callable(scoped_ner):
            passage_ent, sentence_ent, result.passage_sentence_to_entities = scoped_ner(
                passage_texts, self.config.spacy_ner_pipe_batch_size
            )
        else:
            # Legacy synthetic NER clients expose only the aggregate interface.
            passage_ent, sentence_ent = self.ner_client.batch_ner(
                passage_texts, self.config.spacy_ner_pipe_batch_size
            )
        record_env_phase("rebuild_ner", time.perf_counter() - t0)

        entity_texts: set[str] = set()
        sentence_texts: set[str] = set()
        for passage_hash in passage_texts:
            entities = list(passage_ent.get(passage_hash) or [])
            result.passage_ner[passage_hash] = entities
            entity_texts.update(entities)
        for sentence, entities in sentence_ent.items():
            ents = list(entities)
            result.sentence_to_entities[sentence] = ents
            sentence_texts.add(sentence)
            entity_texts.update(ents)

        t0 = time.perf_counter()
        entity_emb, sentence_emb, entity_text = self._encode_entity_sentence_texts(
            entity_texts,
            sentence_texts,
        )
        result.entity_emb_by_hash.update(entity_emb)
        result.sentence_emb_by_hash.update(sentence_emb)
        result.entity_hash_to_text.update(entity_text)
        record_env_phase("rebuild_encode", time.perf_counter() - t0)
        return result

    def _stage_query_ner(
        self,
        queries: list[str],
        query_embeddings: np.ndarray,
    ) -> list[QueryNerResult]:
        """Batch query NER + entity encode. Results aligned 1:1 with ``queries``."""
        if not queries:
            return []

        normalized = [str(query).strip() for query in queries]
        unique_questions = list(dict.fromkeys(question for question in normalized if question))

        entities_by_question: dict[str, list[str]] = {}
        if unique_questions:
            t0 = time.perf_counter()
            entities_by_question = {
                question: sorted(entities)
                for question, entities in self.ner_client.questions_ner(
                    unique_questions,
                    self.config.spacy_ner_pipe_batch_size,
                ).items()
            }
            record_env_phase("question_seed_ner", time.perf_counter() - t0)

        entity_texts: set[str] = set()
        for entities in entities_by_question.values():
            entity_texts.update(entities)

        entity_emb_by_text: dict[str, np.ndarray] = {}
        if entity_texts:
            entity_list = sorted(entity_texts)
            t0 = time.perf_counter()
            encoded = self.config.embedding_model.encode(
                entity_list,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=self.config.embedding_batch_size,
            )
            record_env_phase("question_seed_encode", time.perf_counter() - t0)
            encoded = np.asarray(encoded, dtype=np.float32)
            if encoded.ndim == 1:
                encoded = encoded.reshape(1, -1)
            entity_emb_by_text = {text: encoded[index] for index, text in enumerate(entity_list)}

        results: list[QueryNerResult] = []
        for index, question in enumerate(normalized):
            entities = list(entities_by_question.get(question) or [])
            if entities:
                entity_embeddings = np.stack(
                    [entity_emb_by_text[entity] for entity in entities],
                    axis=0,
                )
            else:
                entity_embeddings = np.zeros((0, 0), dtype=np.float32)
            results.append(
                QueryNerResult(
                    query=question,
                    entities=entities,
                    entity_embeddings=entity_embeddings,
                    query_embedding=np.asarray(query_embeddings[index], dtype=np.float32).reshape(-1),
                )
            )
        return results

    def _encode_entity_sentence_texts(
        self,
        entity_texts: set[str],
        sentence_texts: set[str],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, str]]:
        entity_emb_by_hash: dict[str, np.ndarray] = {}
        sentence_emb_by_hash: dict[str, np.ndarray] = {}
        entity_hash_to_text: dict[str, str] = {}

        unique_texts = sorted(entity_texts | sentence_texts)
        if not unique_texts:
            return entity_emb_by_hash, sentence_emb_by_hash, entity_hash_to_text

        embeddings = self.config.embedding_model.encode(
            unique_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=self.config.embedding_batch_size,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        text_to_vector = {text: embeddings[index] for index, text in enumerate(unique_texts)}

        for text in entity_texts:
            entity_hash = compute_mdhash_id(text, "entity-")
            entity_emb_by_hash[entity_hash] = text_to_vector[text]
            entity_hash_to_text[entity_hash] = text

        for text in sentence_texts:
            sentence_hash = compute_mdhash_id(text, "sentence-")
            sentence_emb_by_hash[sentence_hash] = text_to_vector[text]

        return entity_emb_by_hash, sentence_emb_by_hash, entity_hash_to_text

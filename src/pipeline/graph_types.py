"""Shared graph / retrieval datatypes (no heavy imports)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PassageNerResult:
    """Passage NER + entity/sentence embeddings from one retrieve batch."""

    passage_ner: dict[str, list[str]] = field(default_factory=dict)
    sentence_to_entities: dict[str, list[str]] = field(default_factory=dict)
    entity_emb_by_hash: dict[str, np.ndarray] = field(default_factory=dict)
    sentence_emb_by_hash: dict[str, np.ndarray] = field(default_factory=dict)
    entity_hash_to_text: dict[str, str] = field(default_factory=dict)
    # None supports legacy synthetic fixtures; an explicit empty map is authoritative.
    passage_sentence_to_entities: dict[str, dict[str, list[str]]] | None = None


@dataclass
class QueryNerResult:
    """Query NER + embeddings for PPR (expand query q_i or episode question)."""

    query: str
    entities: list[str]
    entity_embeddings: np.ndarray
    query_embedding: np.ndarray

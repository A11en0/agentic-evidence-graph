#!/usr/bin/env python3
"""FastAPI dense retriever compatible with Search-R1 RL (``POST /retrieve``).

In-process API mirrors upstream ``DenseRetriever``::

    search(query, num=None, return_score=False)
    batch_search(query_list, num=None, return_score=False)

Docs are ``{"contents": "title\\nbody"}``. Observation strings
(``Doc i(Title: ...)``) are formatted by clients via ``passages_to_string``,
matching Search-R1 ``_passages2string``.

Loads ``passage_embedding.parquet``. Query embeddings go to the OpenAI-compatible
embedding server (``.env`` / port 26000). Each HTTP hit includes
``passage_embedding`` for SandGraph.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.common.embedding_client import OpenAIEmbeddingClient, warmup_embedding_query_tokenizer
from src.common.hash_utils import compute_mdhash_id

_PASSAGE_IDX_RE = re.compile(r"^\d+:")


def load_passage_parquet(db_filename: str | Path) -> tuple[list[str], list[str], np.ndarray]:
    """Load ``hash_id`` / ``text`` / embedding matrix from a passage index parquet."""
    import pandas as pd

    path = Path(db_filename)
    if not path.is_file():
        return [], [], np.zeros((0, 0), dtype=np.float32)
    df = pd.read_parquet(path)
    hash_ids = df["hash_id"].astype(str).tolist()
    texts = df["text"].astype(str).tolist()
    emb_col = df["embedding"].tolist()
    if not emb_col:
        return hash_ids, texts, np.zeros((0, 0), dtype=np.float32)
    matrix = np.stack([np.asarray(row, dtype=np.float32).reshape(-1) for row in emb_col], axis=0)
    return hash_ids, texts, matrix


class _PassageIndexView:
    """Read-only view used by DenseSearchRetriever / tests (``.texts``, ``.embeddings``)."""

    __slots__ = ("hash_ids", "texts", "passage_hashes", "embeddings", "_matrix")

    def __init__(self, hash_ids: list[str], texts: list[str], matrix: np.ndarray) -> None:
        self.hash_ids = hash_ids
        self.texts = texts
        # Corpus keys may hash indexed prefixes; episode keys hash exact HTTP contents.
        self.passage_hashes = [
            compute_mdhash_id(passage_to_document_contents(text), "passage-") for text in texts
        ]
        self._matrix = np.asarray(matrix, dtype=np.float32)
        self.embeddings = list(self._matrix) if self._matrix.size else []

    def get_all_embeddings(self) -> np.ndarray:
        return self._matrix



def strip_passage_index_prefix(passage_text: str) -> str:
    text = passage_text.strip()
    match = _PASSAGE_IDX_RE.match(text)
    if match:
        return text[match.end() :].lstrip()
    return text


def passage_to_document_contents(passage_text: str) -> str:
    """Format as ``title\\nbody`` for Search-R1 ``document.contents``."""
    body = strip_passage_index_prefix(passage_text)
    if "\n" in body:
        return body
    return body


def passages_to_string(retrieval_result: list[dict[str, Any]]) -> str:
    """Upstream Search-R1 ``_passages2string`` (HTTP / in-process scored rows)."""
    format_reference = ""
    for idx, doc_item in enumerate(retrieval_result):
        content = doc_item["document"]["contents"]
        title = content.split("\n")[0]
        text = "\n".join(content.split("\n")[1:])
        format_reference += f"Doc {idx + 1}(Title: {title}) {text}\n"
    return format_reference


# Backward-compatible alias used by a few docs / older imports.
passages_to_search_r1_string = passages_to_string


def pack_scored_result(
    docs: list[dict[str, Any]], scores: list[float]
) -> list[dict[str, Any]]:
    """Zip Search-R1 ``(docs, scores)`` into HTTP-shaped scored rows."""
    return [{"document": doc, "score": float(score)} for doc, score in zip(docs, scores)]


class DenseSearchRetriever:
    """In-process dense retriever over ``passage_embedding.parquet``.

    Public surface mirrors Search-R1 ``BaseRetriever`` / ``DenseRetriever``.
    """

    def __init__(
        self,
        *,
        embedding_model: Any,
        working_dir: str | None = None,
        dataset_name: str = "",
        db_filename: str | None = None,
        top_k: int = 5,
        batch_size: int = 32,
    ) -> None:
        del dataset_name  # kept for call-site compatibility; unused
        self.top_k = top_k
        self.batch_size = batch_size
        self.embedding_model = embedding_model

        if db_filename:
            db_path = db_filename
            store_dir = os.path.dirname(os.path.abspath(db_path)) or "."
        else:
            if not working_dir:
                raise ValueError("Pass working_dir or db_filename")
            store_dir = working_dir
            db_path = os.path.join(store_dir, "passage_embedding.parquet")
        os.makedirs(store_dir, exist_ok=True)
        self._db_path = db_path
        self._reload_passage_index()

    def _reload_passage_index(self) -> None:
        hash_ids, texts, matrix = load_passage_parquet(self._db_path)
        self.passage_store = _PassageIndexView(hash_ids, texts, matrix)

    def index(self, passages: list[str]) -> None:
        """Embed + write parquet (baseline online index). Prefer ``build_passage_index`` offline."""
        from src.data.build_passage_index import write_passage_index

        write_passage_index(
            self._db_path,
            passages,
            self.embedding_model,
            batch_size=self.batch_size,
            namespace="passage",
        )
        self._reload_passage_index()

    @staticmethod
    def _topk_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
        scores = np.asarray(scores).reshape(-1)
        count = min(max(0, int(top_k)), int(scores.size))
        if count == 0:
            return np.zeros(0, dtype=np.intp)
        if count == scores.size:
            candidates = np.arange(scores.size, dtype=np.intp)
        else:
            partitioned = np.argpartition(scores, -count)[-count:]
            cutoff = np.min(scores[partitioned])
            above = np.flatnonzero(scores > cutoff)
            tied = np.flatnonzero(scores == cutoff)
            candidates = np.concatenate((above, tied[: count - above.size]))
        # Score descending, row index ascending for deterministic ties.
        order = np.lexsort((candidates, -scores[candidates]))
        return candidates[order]

    def _resolve_num(self, num: int | None) -> int:
        return self.top_k if num is None else int(num)

    def _search_indices(
        self, queries: list[str], *, num: int,
        exclude_hashes: list[list[str]] | None = None,
        anchor_entities: list[list[str]] | None = None,
        anchor_boost: float = 0.05,
    ) -> list[list[tuple[int, float]]]:
        if not queries:
            return []
        passage_embeddings = self.passage_store.get_all_embeddings()
        if passage_embeddings.size == 0:
            raise RuntimeError(
                "Passage index empty; build with python -m src.data.build_passage_index "
                "or call DenseSearchRetriever.index()."
            )
        query_embeddings = np.stack(
            [
                np.asarray(
                    self.embedding_model.encode_query(
                        query,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                        batch_size=self.batch_size,
                    ),
                    dtype=np.float32,
                ).reshape(-1)
                for query in queries
            ],
            axis=0,
        )
        if not np.isfinite(query_embeddings).all():
            raise RuntimeError("Query encoder returned a non-finite embedding.")
        if query_embeddings.shape[1] != passage_embeddings.shape[1]:
            raise RuntimeError(
                "Query/passage embedding dimension mismatch: "
                f"query={query_embeddings.shape[1]}, passage={passage_embeddings.shape[1]}"
            )
        score_matrix = np.asarray(passage_embeddings @ query_embeddings.T, dtype=np.float32)
        if not np.isfinite(score_matrix).all():
            raise RuntimeError("Passage index produced non-finite retrieval scores.")
        rows: list[list[tuple[int, float]]] = []
        for column in range(score_matrix.shape[1]):
            scores = score_matrix[:, column]
            excluded = set(exclude_hashes[column]) if exclude_hashes else set()
            anchors = list(dict.fromkeys(
                entity.strip().casefold() for entity in (anchor_entities[column] if anchor_entities else [])
                if entity.strip()
            ))
            if not excluded and not anchors:
                indices = self._topk_indices(scores, num)
                rows.append([(int(i), float(scores[int(i)])) for i in indices])
                continue
            oversample_k = min(len(self.passage_store.texts), max(num * 8, 50))
            candidates = [int(i) for i in self._topk_indices(scores, oversample_k)
                          if self.passage_store.passage_hashes[int(i)] not in excluded]
            if len(candidates) < num:
                # Refill from the full dense row without another encode / retrieval RPC.
                available_scores = scores.copy()
                blocked = np.fromiter(
                    (h in excluded for h in self.passage_store.passage_hashes), dtype=bool,
                    count=len(self.passage_store.passage_hashes),
                )
                available_scores[blocked] = -np.inf
                available_scores[candidates] = -np.inf
                missing = num - len(candidates)
                candidates.extend(int(i) for i in self._topk_indices(available_scores, missing)
                                  if np.isfinite(available_scores[int(i)]))
            hits = []
            for i in candidates:
                score = float(scores[i])
                if anchors and anchor_boost > 0:
                    text = passage_to_document_contents(self.passage_store.texts[i]).casefold()
                    score += anchor_boost * sum(entity in text for entity in anchors)
                hits.append((i, score))
            # Python's stable sort preserves dense rank / corpus row order at ties.
            hits.sort(key=lambda hit: -hit[1])
            rows.append(hits[:num])
        return rows

    def _batch_index_rows(
        self, queries: list[str], *, num: int,
        exclude_hashes: list[list[str]] | list[str] | None = None,
        anchor_entities: list[list[str]] | None = None,
        anchor_boost: float = 0.05,
    ) -> list[list[tuple[int, float]]]:
        """Keep per-query options aligned even when some queries are empty."""
        if exclude_hashes and isinstance(exclude_hashes[0], str):
            excluded_batch = [exclude_hashes for _ in queries]
        elif exclude_hashes:
            if len(exclude_hashes) != len(queries):
                raise ValueError("exclude_hashes must have one row per query")
            excluded_batch = exclude_hashes
        else:
            excluded_batch = [[] for _ in queries]
        if anchor_entities and len(anchor_entities) != len(queries):
            raise ValueError("anchor_entities must have one row per query")
        anchors_batch = anchor_entities or [[] for _ in queries]
        rows: list[list[tuple[int, float]]] = [[] for _ in queries]
        slots = [i for i, query in enumerate(queries) if str(query or "").strip()]
        if num > 0 and slots:
            searched = self._search_indices(
                [str(queries[i]).strip() for i in slots], num=num,
                exclude_hashes=[excluded_batch[i] for i in slots],
                anchor_entities=[anchors_batch[i] for i in slots], anchor_boost=anchor_boost,
            )
            for slot, hits in zip(slots, searched, strict=True):
                rows[slot] = hits
        return rows

    def _doc_at(self, passage_index: int) -> dict[str, str]:
        return {
            "contents": passage_to_document_contents(self.passage_store.texts[passage_index])
        }

    def _rows_to_docs_scores(
        self, index_rows: list[list[tuple[int, float]]]
    ) -> tuple[list[list[dict[str, str]]], list[list[float]]]:
        docs_batch: list[list[dict[str, str]]] = []
        scores_batch: list[list[float]] = []
        for hits in index_rows:
            docs_batch.append([self._doc_at(i) for i, _ in hits])
            scores_batch.append([score for _, score in hits])
        return docs_batch, scores_batch

    def search(
        self,
        query: str,
        num: int | None = None,
        return_score: bool = False,
        *,
        exclude_hashes: list[list[str]] | list[str] | None = None,
        anchor_entities: list[list[str]] | None = None,
        anchor_boost: float = 0.05,
    ) -> list[dict[str, str]] | tuple[list[dict[str, str]], list[float]]:
        """Search-R1 ``DenseRetriever.search``: docs, or ``(docs, scores)``."""
        budget = self._resolve_num(num)
        q = str(query or "").strip()
        if budget < 1 or not q:
            empty_docs: list[dict[str, str]] = []
            empty_scores: list[float] = []
            return (empty_docs, empty_scores) if return_score else empty_docs
        docs_batch, scores_batch = self._rows_to_docs_scores(
            self._batch_index_rows([q], num=budget, exclude_hashes=exclude_hashes,
                                   anchor_entities=anchor_entities, anchor_boost=anchor_boost)
        )
        if return_score:
            return docs_batch[0], scores_batch[0]
        return docs_batch[0]

    def batch_search(
        self,
        query_list: list[str] | str,
        num: int | None = None,
        return_score: bool = False,
        *,
        exclude_hashes: list[list[str]] | list[str] | None = None,
        anchor_entities: list[list[str]] | None = None,
        anchor_boost: float = 0.05,
    ) -> list[list[dict[str, str]]] | tuple[list[list[dict[str, str]]], list[list[float]]]:
        """Search-R1 ``DenseRetriever.batch_search``."""
        if isinstance(query_list, str):
            query_list = [query_list]
        budget = self._resolve_num(num)
        if budget < 1:
            empty = [[] for _ in query_list]
            return (empty, empty) if return_score else empty
        docs_out, scores_out = self._rows_to_docs_scores(self._batch_index_rows(
            query_list, num=budget, exclude_hashes=exclude_hashes,
            anchor_entities=anchor_entities, anchor_boost=anchor_boost,
        ))
        if return_score:
            return docs_out, scores_out
        return docs_out

    def _batch_retrieve_api(
        self,
        queries: list[str],
        *,
        num: int,
        return_scores: bool = True,
        exclude_hashes: list[list[str]] | list[str] | None = None,
        anchor_entities: list[list[str]] | None = None,
        anchor_boost: float = 0.05,
    ) -> list[Any]:
        """HTTP ``/retrieve`` payload rows (SandGraph adds ``passage_embedding``)."""
        if num < 1:
            return [[] for _ in queries]
        index_rows = self._batch_index_rows(
            queries, num=num, exclude_hashes=exclude_hashes,
            anchor_entities=anchor_entities, anchor_boost=anchor_boost,
        )
        passage_embeddings = self.passage_store.get_all_embeddings()
        out: list[Any] = []
        for hits in index_rows:
            docs = [self._doc_at(i) for i, _ in hits]
            if not return_scores:
                out.append(docs)
                continue
            row: list[dict[str, Any]] = []
            for passage_index, score in hits:
                embedding = np.asarray(
                    passage_embeddings[passage_index], dtype=np.float32
                )
                row.append(
                    {
                        "document": self._doc_at(passage_index),
                        "score": float(score),
                        "passage_embedding": embedding.tolist(),
                    }
                )
            out.append(row)
        return out


def load_retriever(
    *,
    index_path: Path,
    embedding_model: str,
    top_k: int,
) -> DenseSearchRetriever:
    client = OpenAIEmbeddingClient(model=embedding_model)
    retriever = DenseSearchRetriever(
        embedding_model=client,
        db_filename=str(index_path),
        top_k=top_k,
    )
    n = len(retriever.passage_store.hash_ids)
    if n == 0:
        raise RuntimeError(f"Empty passage index at {index_path}")
    print(f"Loaded index {index_path} ({n} passages)", flush=True)
    return retriever


class RetrieveRequest(BaseModel):
    queries: list[str]
    topk: int | None = None
    return_scores: bool = True
    exclude_hashes: list[list[str]] | list[str] | None = None
    anchor_entities: list[list[str]] | None = None
    anchor_boost: float = 0.05


# Name used by v2 callers; preserve the existing public request class.
SearchRequest = RetrieveRequest


def create_app(retriever: DenseSearchRetriever, default_topk: int) -> FastAPI:
    app = FastAPI()

    @app.post("/retrieve")
    def retrieve(req: RetrieveRequest) -> dict[str, Any]:
        topk = req.topk or default_topk
        try:
            batch = retriever._batch_retrieve_api(
                req.queries, num=topk, return_scores=bool(req.return_scores),
                exclude_hashes=req.exclude_hashes, anchor_entities=req.anchor_entities,
                anchor_boost=req.anchor_boost,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"result": batch}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve Search-R1 /retrieve from a passage_embedding.parquet file."
    )
    parser.add_argument(
        "--index_path",
        type=Path,
        required=True,
        help="Path to passage_embedding.parquet",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--embedding_model", type=str, default="")
    args = parser.parse_args()
    emb = args.embedding_model.strip() or os.environ.get("EMBEDDING_MODEL", "").strip()
    if not emb:
        raise SystemExit("Set EMBEDDING_MODEL or pass --embedding_model")

    index_path = args.index_path.expanduser().resolve()
    if not index_path.is_file():
        raise SystemExit(f"--index_path not found: {index_path}")

    retriever = load_retriever(
        index_path=index_path,
        embedding_model=emb,
        top_k=args.topk,
    )
    warmup_embedding_query_tokenizer()
    app = create_app(retriever, args.topk)
    print(f"Serving on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

"""HTTP client for the dense retrieval service (``retrieval_http_server``).

Search-R1 compatible ``POST /retrieve``; each hit includes ``passage_embedding``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.error import HTTPError, URLError

import numpy as np

from src.common.env import direct_urlopen, require_retrieve_url
from src.common.hash_utils import compute_mdhash_id


def topk_indices(scores: np.ndarray, budget: int) -> np.ndarray:
    """Exact deterministic top-k without sorting the full corpus."""
    scores = np.asarray(scores).reshape(-1)
    count = min(max(0, int(budget)), int(scores.size))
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
    return candidates[np.lexsort((candidates, -scores[candidates]))]


@dataclass(frozen=True)
class RetrievalPassage:
    """One retrieved passage. ``passage_hash`` is a local key derived from ``text``."""

    passage_hash: str
    text: str
    score: float
    embedding: np.ndarray


class RetrievalHttpClient:
    """HTTP retriever: Search-R1 ``POST /retrieve`` plus ``passage_embedding``."""

    def __init__(self, retrieve_url: str | None = None) -> None:
        self._retrieve_url = (retrieve_url or "").strip() or require_retrieve_url()

    def retrieve_batch(
        self, queries: list[str], topk: int, *,
        exclude_hashes_batch: list[list[str]] | None = None,
        anchor_entities_batch: list[list[str]] | None = None,
        anchor_boost: float = 0.0,
    ) -> list[list[RetrievalPassage]]:
        """HTTP retrieve; results aligned 1:1 with ``queries``."""
        if not queries:
            return []
        budget = max(1, int(topk))
        request = {"queries": [str(q) for q in queries], "topk": budget, "return_scores": True}
        for name, batch in (("exclude_hashes", exclude_hashes_batch),
                            ("anchor_entities", anchor_entities_batch)):
            if batch is not None and len(batch) != len(queries):
                raise ValueError(f"{name} must have one row per query")
            if batch and any(batch):
                request[name] = batch
        if "anchor_entities" in request:
            request["anchor_boost"] = float(anchor_boost)
        payload = json.dumps(request).encode("utf-8")
        last_exc: Exception | None = None
        for attempt in range(5):
            try:
                with direct_urlopen(
                    self._retrieve_url,
                    data=payload,
                    timeout=300.0,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                ) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                last_exc = None
                break
            except HTTPError as e:
                # HTTPError holds a file handle; Ray cannot pickle it across actors.
                raise RuntimeError(f"retrieve HTTP {e.code} {e.reason} url={self._retrieve_url}") from None
            except (URLError, TimeoutError, OSError) as e:
                last_exc = e
                if attempt < 4:
                    import time
                    time.sleep(min(15.0, 2.0 ** attempt))
                else:
                    raise RuntimeError(f"retrieve timeout/network error after 5 attempts url={self._retrieve_url}: {e}") from None
        if last_exc is not None:
            raise RuntimeError(f"retrieve failed url={self._retrieve_url}: {last_exc}") from None
        if not isinstance(body, dict):
            raise RuntimeError("retrieve response must be an object")
        rows = body.get("result")
        if not isinstance(rows, list) or len(rows) != len(queries):
            raise RuntimeError(
                f"retrieve returned {0 if not isinstance(rows, list) else len(rows)} rows for {len(queries)} queries"
            )
        return [self._passages_from_row(row, budget=budget) for row in rows]

    def _passages_from_row(self, row: object, budget: int) -> list[RetrievalPassage]:
        if not isinstance(row, list):
            raise RuntimeError("retrieve row must be a list of documents")
        passages: list[RetrievalPassage] = []
        for item in row[:budget]:
            if not isinstance(item, dict):
                raise RuntimeError("retrieve item must be an object")
            doc = item.get("document") or {}
            if not isinstance(doc, dict):
                raise RuntimeError("retrieve document must be an object")
            text = doc.get("contents")
            if not isinstance(text, str) or not text:
                raise RuntimeError("retrieve passage missing document.contents")
            try:
                score = float(item["score"])
            except (KeyError, TypeError, ValueError):
                raise RuntimeError("retrieve passage has invalid score") from None
            if not np.isfinite(score):
                raise RuntimeError("retrieve passage has invalid score")
            try:
                embedding = np.asarray(item.get("passage_embedding"), dtype=np.float32).reshape(-1)
            except (TypeError, ValueError):
                raise RuntimeError("retrieve passage has invalid passage_embedding") from None
            if embedding.size == 0 or not np.isfinite(embedding).all():
                raise RuntimeError("retrieve passage has invalid passage_embedding")
            passages.append(
                RetrievalPassage(
                    passage_hash=compute_mdhash_id(text, "passage-"),
                    text=text,
                    score=score,
                    embedding=embedding,
                )
            )
        return passages

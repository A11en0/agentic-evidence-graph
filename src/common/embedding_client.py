"""OpenAI-compatible embedding client for LinearRAG-style ``encode(...)`` callers."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import httpx
import numpy as np

from src.common.env import embedding_base_url, openai_api_key

logger = logging.getLogger(__name__)

# Upstream Search-R1 ``retrieval_query_max_length``; stays below typical BGE vLLM limit (512).
DEFAULT_EMBEDDING_QUERY_MAX_TOKENS = 256

# tiktoken's default cache is /tmp/data-gym-cache (wiped on reboot). Keep cl100k_base
# on disk so retrieve does not re-download from Azure on every cold start.
_DEFAULT_TIKTOKEN_CACHE_DIR = Path.home() / ".cache" / "tiktoken"
_TIKTOKEN_ENC = None


def _model_family(model: str) -> str:
    name = (model or "").strip().lower()
    if "e5" in name:
        return "e5"
    return ""


def apply_embedding_input_prefix(
    text: str,
    *,
    model: str,
    is_query: bool,
) -> str:
    """E5 needs ``query:`` / ``passage:``; BGE and others stay unprefixed (legacy)."""
    body = (text or "").strip()
    if not body:
        return body
    if _model_family(model) != "e5":
        return body
    prefix = "query: " if is_query else "passage: "
    if body.lower().startswith(("query:", "passage:")):
        return body
    return prefix + body


def _tiktoken_encoding():
    """Load ``cl100k_base`` once; prefer a persistent cache over Azure blob."""
    global _TIKTOKEN_ENC
    if _TIKTOKEN_ENC is not None:
        return _TIKTOKEN_ENC
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(_DEFAULT_TIKTOKEN_CACHE_DIR))
    try:
        import tiktoken
    except ImportError as e:
        raise RuntimeError("tiktoken is required for embedding query truncation") from e
    try:
        _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
    except Exception as e:
        cache = os.environ.get("TIKTOKEN_CACHE_DIR", "")
        raise RuntimeError(
            "Failed to load tiktoken cl100k_base. It downloads once from "
            "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken "
            f"into TIKTOKEN_CACHE_DIR ({cache}). A flaky HTTP_PROXY (e.g. local frps) "
            "often breaks that TLS download even when curl ifconfig.me works. "
            "Seed the cache, then restart retrieve."
        ) from e
    return _TIKTOKEN_ENC


def warmup_embedding_query_tokenizer() -> None:
    """Fail at process start if cl100k_base is missing, not on the first /retrieve."""
    _tiktoken_encoding()


def truncate_embedding_query(
    query: str,
    *,
    max_tokens: int = DEFAULT_EMBEDDING_QUERY_MAX_TOKENS,
) -> str:
    """Truncate a retrieval query before embedding (keep prefix; tiktoken estimate)."""
    text = (query or "").strip()
    if not text or max_tokens < 1:
        return text

    enc = _tiktoken_encoding()
    tokens = enc.encode(text)
    if len(tokens) <= max_tokens:
        return text

    truncated = enc.decode(tokens[:max_tokens]).strip()
    logger.warning(
        "Truncated embedding query from %d to %d tokens: %r...",
        len(tokens),
        max_tokens,
        truncated[:120],
    )
    return truncated


class EmbeddingService(Protocol):
    def encode(
        self,
        sentences: str | Sequence[str],
        *,
        normalize_embeddings: bool = True,
        batch_size: int = 128,
        show_progress_bar: bool = False,
        **kwargs: Any,
    ) -> np.ndarray: ...

    def encode_query(
        self,
        query: str,
        *,
        normalize_embeddings: bool = True,
        batch_size: int = 128,
        show_progress_bar: bool = False,
        **kwargs: Any,
    ) -> np.ndarray: ...


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    out = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return out / norms


def _resolve_served_embedding_model(client: Any, requested: str) -> str:
    """Map a local weight path to the vLLM ``--served-model-name`` via GET /v1/models."""
    requested = (requested or "").strip()
    try:
        listed = client.models.list()
        ids = [str(getattr(m, "id", "") or "") for m in (listed.data or [])]
        ids = [i for i in ids if i]
    except Exception as exc:
        logger.debug("Could not list embedding models: %s", exc)
        return requested
    if not ids:
        return requested
    if requested in ids:
        return requested
    req_norm = requested.rstrip("/")
    req_name = os.path.basename(req_norm)
    for mid in ids:
        if req_norm.endswith(mid) or req_name == os.path.basename(mid.rstrip("/")):
            logger.info("EMBEDDING_MODEL=%s not served; using %s", requested, mid)
            return mid
    if len(ids) == 1:
        logger.warning(
            "EMBEDDING_MODEL=%s is not on the embedding server; using served id %s",
            requested,
            ids[0],
        )
        return ids[0]
    logger.warning(
        "EMBEDDING_MODEL=%s is not among served models %s; requests may 404",
        requested,
        ids,
    )
    return requested


class OpenAIEmbeddingClient:
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        query_max_tokens: int | None = None,
    ) -> None:
        if query_max_tokens is None:
            env_cap = (os.environ.get("EMBEDDING_QUERY_MAX_TOKENS") or "").strip()
            query_max_tokens = (
                int(env_cap) if env_cap else DEFAULT_EMBEDDING_QUERY_MAX_TOKENS
            )
        self._query_max_tokens = query_max_tokens
        if api_key is not None:
            key = api_key
        else:
            bind_key = (os.environ.get("EMBEDDING_BINDING_API_KEY") or "").strip()
            key = bind_key or openai_api_key(require=False) or "EMPTY"
        base = base_url if base_url is not None else embedding_base_url()
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError("Install openai: pip install openai") from e
        http_client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=min(30.0, timeout)),
            trust_env=False,
        )
        kwargs: dict[str, Any] = {"api_key": key, "http_client": http_client}
        if base:
            kwargs["base_url"] = base
        self._client = OpenAI(**kwargs)
        # Train scripts often set EMBEDDING_MODEL to the local weight dir;
        # vLLM OpenAI API requires --served-model-name (e.g. BAAI/bge-large-en-v1.5).
        self._model = _resolve_served_embedding_model(self._client, model)

    @property
    def model(self) -> str:
        return self._model

    def encode_query(
        self,
        query: str,
        *,
        normalize_embeddings: bool = True,
        batch_size: int = 128,
        show_progress_bar: bool = False,
        **kwargs: Any,
    ) -> np.ndarray:
        """Embed one retrieval query (truncate; E5 gets ``query:`` prefix)."""
        del kwargs
        capped = truncate_embedding_query(query, max_tokens=self._query_max_tokens)
        prefixed = apply_embedding_input_prefix(capped, model=self._model, is_query=True)
        return self.encode(
            prefixed,
            normalize_embeddings=normalize_embeddings,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            _already_prefixed=True,
        )

    def encode_queries(
        self,
        queries: Sequence[str],
        *,
        normalize_embeddings: bool = True,
        batch_size: int = 128,
        show_progress_bar: bool = False,
        **kwargs: Any,
    ) -> np.ndarray:
        """Embed many retrieval queries (truncate; E5 gets ``query:`` prefix)."""
        del kwargs, show_progress_bar
        texts = [
            apply_embedding_input_prefix(
                truncate_embedding_query(str(q), max_tokens=self._query_max_tokens),
                model=self._model,
                is_query=True,
            )
            for q in queries
        ]
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return self.encode(
            texts,
            normalize_embeddings=normalize_embeddings,
            batch_size=batch_size,
            _already_prefixed=True,
        )

    def encode(
        self,
        sentences: str | Sequence[str],
        *,
        normalize_embeddings: bool = True,
        batch_size: int = 128,
        show_progress_bar: bool = False,
        **kwargs: Any,
    ) -> np.ndarray:
        already_prefixed = bool(kwargs.pop("_already_prefixed", False))
        del show_progress_bar
        if kwargs:
            logger.debug("OpenAIEmbeddingClient.encode ignored kwargs: %s", kwargs)

        if isinstance(sentences, str):
            text = (
                sentences
                if already_prefixed
                else apply_embedding_input_prefix(sentences, model=self._model, is_query=False)
            )
            vecs = self._embed_batch([text], batch_size=batch_size)
            out = vecs[0].astype(np.float32, copy=False)
            if normalize_embeddings:
                n = float(np.linalg.norm(out))
                if n > 1e-12:
                    out = (out / n).astype(np.float32)
            return out

        texts = list(sentences)
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if not already_prefixed:
            texts = [
                apply_embedding_input_prefix(t, model=self._model, is_query=False)
                for t in texts
            ]
        mat = self._embed_batch(texts, batch_size=max(1, batch_size))
        if normalize_embeddings:
            mat = _l2_normalize_rows(mat)
        return mat

    def _embed_batch(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float32)

        batch_size = max(1, batch_size)
        out: np.ndarray | None = None
        write_at = 0

        for start in range(0, n, batch_size):
            chunk = texts[start : start + batch_size]
            resp = self._client.embeddings.create(model=self._model, input=chunk)
            data = sorted(resp.data, key=lambda d: d.index)
            if not data:
                continue

            if out is None:
                dim = len(data[0].embedding)
                out = np.empty((n, dim), dtype=np.float32)

            for item in data:
                out[write_at] = item.embedding
                write_at += 1

        if out is None:
            return np.zeros((0, 0), dtype=np.float32)
        if write_at != n:
            logger.warning(
                "Embedding API returned %d/%d rows; truncating output matrix",
                write_at,
                n,
            )
            out = out[:write_at]
        return out


def create_embedding_client(
    *,
    model: str,
    base_url: str,
    api_key: str = "EMPTY",
    timeout: float = 120.0,
) -> OpenAIEmbeddingClient:
    """OpenAI-compatible client for a local or remote vLLM pooling server."""
    return OpenAIEmbeddingClient(
        model=model,
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        timeout=timeout,
    )


def default_embedding_model() -> str:
    return (os.environ.get("EMBEDDING_MODEL") or "BAAI/bge-large-en-v1.5").strip()

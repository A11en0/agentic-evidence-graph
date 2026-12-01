# Copyright (c) SandGraph contributors.
"""Truncate Graph-R1 corpus texts before BGE/vLLM embedding (FlagEmbedding parity).

Official Graph-R1 ``script_build.embed_knowledge`` uses ``FlagAutoModel.encode_corpus``,
which truncates to the model max length (512 for ``BAAI/bge-large-en-v1.5``). Our
OpenAI-compatible vLLM path rejects over-limit inputs with HTTP 400, so we mirror
that truncation only on the Graph-R1 embedding path — not in shared ``embedding.py``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Match BGE-large / FlagEmbedding default encode max_length.
GRAPH_R1_EMBED_MAX_LENGTH = 512

_tokenizer_cache: dict[str, Any] = {}
_truncate_warn_budget = 5


def _candidate_tokenizer_paths(model_name: str) -> list[str]:
    """Resolve HF id / served-model-name to a local tokenizer directory when possible."""
    name = (model_name or "").strip()
    out: list[str] = []
    seen: set[str] = set()

    def add(p: str | Path | None) -> None:
        if not p:
            return
        s = str(Path(p).expanduser())
        if s in seen:
            return
        seen.add(s)
        out.append(s)

    # Explicit override (path to tokenizer / model dir).
    add(os.environ.get("EMBEDDING_TOKENIZER_PATH"))
    # Train scripts often set EMBEDDING_MODEL to the local weight dir.
    emb_env = (os.environ.get("EMBEDDING_MODEL") or "").strip()
    if emb_env and (emb_env.startswith("/") or emb_env.startswith("~") or Path(emb_env).exists()):
        add(emb_env)

    if name:
        add(name)
        # Common local layout used in this repo: ~/model/BAAI/bge-large-en-v1.5
        add(Path.home() / "model" / name)

    return out


def _get_tokenizer(model_name: str | None) -> Any | None:
    name = (model_name or "BAAI/bge-large-en-v1.5").strip() or "BAAI/bge-large-en-v1.5"
    if name in _tokenizer_cache:
        return _tokenizer_cache[name]
    try:
        from transformers import AutoTokenizer
    except ImportError:
        logger.warning(
            "transformers not installed; Graph-R1 embed truncation falls back to char cap"
        )
        _tokenizer_cache[name] = None
        return None

    errors: list[str] = []
    for path in _candidate_tokenizer_paths(name):
        local_only = Path(path).exists()
        try:
            tok = AutoTokenizer.from_pretrained(
                path,
                trust_remote_code=True,
                local_files_only=local_only,
            )
            logger.info("Graph-R1 embed truncation using tokenizer from %s", path)
            _tokenizer_cache[name] = tok
            return tok
        except Exception as e:
            errors.append(f"{path}: {e}")

    logger.warning(
        "Failed to load BGE tokenizer for %r; falling back to conservative char cap. Tried: %s",
        name,
        "; ".join(errors[:3]),
    )
    _tokenizer_cache[name] = None
    return None


def _warn_truncate(msg: str, *args: Any) -> None:
    global _truncate_warn_budget
    if _truncate_warn_budget <= 0:
        return
    logger.warning(msg, *args)
    _truncate_warn_budget -= 1
    if _truncate_warn_budget == 0:
        logger.warning("Further Graph-R1 embed truncation warnings suppressed")


def _graph_r1_embed_char_cap(max_length: int) -> int:
    # Conservative bound used by the no-tokenizer fallback; safe fast-path for BGE English.
    return max(64, (max_length - 2) * 3)


def truncate_graph_r1_embed_text(
    text: str,
    *,
    model_name: str | None = None,
    max_length: int = GRAPH_R1_EMBED_MAX_LENGTH,
) -> str:
    """Truncate one corpus string the way FlagEmbedding would before encode_corpus."""
    text = text or ""
    if not text or max_length < 1:
        return text

    char_cap = _graph_r1_embed_char_cap(max_length)
    if len(text) <= char_cap:
        return text

    tok = _get_tokenizer(model_name)
    if tok is not None:
        # Probe length without transformers' "exceeds model_max_length" warning.
        prev_max = getattr(tok, "model_max_length", None)
        try:
            tok.model_max_length = int(1e9)
            full_ids = tok.encode(text, add_special_tokens=True)
        finally:
            if prev_max is not None:
                tok.model_max_length = prev_max
        if len(full_ids) <= max_length:
            return text
        ids = tok.encode(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
        )
        truncated = tok.decode(ids, skip_special_tokens=True)
        _warn_truncate(
            "Truncated Graph-R1 embed text from %d to <=%d BGE tokens: %r...",
            len(full_ids),
            max_length,
            truncated[:120],
        )
        return truncated

    # Last resort: BGE English ≈ ≥1 token / 3 chars including specials; stay well under 512.
    # tiktoken underestimates vs WordPiece and previously still hit vLLM 400.
    truncated = text[:char_cap].rstrip()
    _warn_truncate(
        "Truncated Graph-R1 embed text from %d to %d chars (no BGE tokenizer): %r...",
        len(text),
        char_cap,
        truncated[:120],
    )
    return truncated


def truncate_graph_r1_embed_texts(
    texts: Sequence[str],
    *,
    model_name: str | None = None,
    max_length: int = GRAPH_R1_EMBED_MAX_LENGTH,
) -> list[str]:
    return [
        truncate_graph_r1_embed_text(t, model_name=model_name, max_length=max_length)
        for t in texts
    ]


class GraphR1EmbeddingAdapter:
    """Wrap a shared embedding client; truncate only ``encode`` (corpus), not queries."""

    def __init__(
        self,
        inner: Any,
        *,
        model_name: str | None = None,
        max_length: int = GRAPH_R1_EMBED_MAX_LENGTH,
    ) -> None:
        self._inner = inner
        self._model_name = model_name or getattr(inner, "model", None)
        self._max_length = max_length

    @property
    def model(self) -> str | None:
        return getattr(self._inner, "model", self._model_name)

    def encode_query(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.encode_query(*args, **kwargs)

    def encode(
        self,
        sentences: str | Sequence[str],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if isinstance(sentences, str):
            capped = truncate_graph_r1_embed_text(
                sentences,
                model_name=self._model_name,
                max_length=self._max_length,
            )
            return self._inner.encode(capped, *args, **kwargs)
        capped_list = truncate_graph_r1_embed_texts(
            sentences,
            model_name=self._model_name,
            max_length=self._max_length,
        )
        return self._inner.encode(capped_list, *args, **kwargs)

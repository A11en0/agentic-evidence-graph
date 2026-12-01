"""Corpus retrieval units: native Graph-R1 QA contexts, sentence-pack only if overlong.

BGE-large-en-v1.5 ``max_position_embeddings`` is 512 including ``[CLS]`` / ``[SEP]``,
so the text budget is 510 WordPiece tokens. Do not sliding-window mega-docs.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from functools import lru_cache

# BERT/BGE special tokens occupy 2 of the 512 positions.
BGE_MAX_CONTENT_TOKENS = 510

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(\[])")


def split_title_body(context: str) -> tuple[str, str]:
    """Wiki-18 / 2Wiki convention: optional ``{title}\\n{body}``; else body only."""
    text = str(context or "").strip()
    if "\n" not in text:
        return "", text
    title, body = text.split("\n", 1)
    title, body = title.strip(), body.strip()
    if title and body:
        return title, body
    return "", text


def _tiktoken_len(text: str) -> int:
    import tiktoken

    return len(tiktoken.get_encoding("cl100k_base").encode(text))


@lru_cache(maxsize=1)
def _hf_tokenizer():
    model = (
        os.environ.get("SANDGRAPH_EMBED_TOKENIZER")
        or os.environ.get("EMBEDDING_MODEL")
        or "BAAI/bge-large-en-v1.5"
    ).strip()
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    try:
        return AutoTokenizer.from_pretrained(model, use_fast=True, local_files_only=True)
    except Exception:
        try:
            return AutoTokenizer.from_pretrained(model, use_fast=True)
        except Exception:
            return None


def embedding_token_len(text: str) -> int:
    """Token count for the dense encoder (BGE WordPiece when available)."""
    tok = _hf_tokenizer()
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False))
    return _tiktoken_len(text)


@lru_cache(maxsize=1)
def _sentencizer():
    import spacy

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


def _sentences(text: str) -> list[str]:
    body = str(text or "").strip()
    if not body:
        return []
    try:
        doc = _sentencizer()(body)
        sents = [s.text.strip() for s in doc.sents if s.text.strip()]
        if sents:
            return sents
    except Exception:
        pass
    parts = [p.strip() for p in _SENT_SPLIT.split(body) if p.strip()]
    return parts or [body]


def _with_title(title: str, body: str) -> str:
    body = body.strip()
    title = title.strip()
    if title and body:
        return f"{title}\n{body}"
    return title or body


def _pack_words(text: str, *, max_tokens: int, token_len: Callable[[str], int]) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    buf: list[str] = []
    for word in words:
        trial = " ".join(buf + [word])
        if buf and token_len(trial) > max_tokens:
            chunks.append(" ".join(buf))
            buf = [word]
        else:
            buf.append(word)
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def pack_text_to_max_tokens(
    text: str,
    *,
    max_tokens: int = BGE_MAX_CONTENT_TOKENS,
    token_len: Callable[[str], int] | None = None,
) -> list[str]:
    """Keep ``text`` if it fits; otherwise pack sentences (then words) under *max_tokens*."""
    count = token_len or embedding_token_len
    body = str(text or "").strip()
    if not body:
        return []
    if count(body) <= max_tokens:
        return [body]

    out: list[str] = []
    buf = ""
    for sent in _sentences(body):
        pieces = [sent] if count(sent) <= max_tokens else _pack_words(sent, max_tokens=max_tokens, token_len=count)
        for piece in pieces:
            trial = f"{buf} {piece}".strip() if buf else piece
            if buf and count(trial) > max_tokens:
                out.append(buf)
                buf = piece
            else:
                buf = trial
    if buf:
        out.append(buf)
    return out


def passages_from_context_item(
    context: str,
    *,
    max_tokens: int = BGE_MAX_CONTENT_TOKENS,
) -> list[dict[str, str]]:
    """One Graph-R1 QA ``context`` string → one or more ``{title, text}`` retrieval rows.

    ``load_corpus_docs`` embeds ``title + "\\n" + text`` when title is set, so *text*
    is the body only when a title line is present. Token budget includes that prefix.
    """
    title, body = split_title_body(context)
    if not body and not title:
        return []

    def token_len(s: str) -> int:
        return embedding_token_len(_with_title(title, s) if title else s)

    packed = pack_text_to_max_tokens(body or title, max_tokens=max_tokens, token_len=token_len)
    if not packed:
        return []
    if title:
        return [{"title": title, "text": p} for p in packed]
    return [{"title": "", "text": p} for p in packed]


def unique_context_passages(
    context_items: list[str],
    *,
    max_tokens: int = BGE_MAX_CONTENT_TOKENS,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Dedup native context strings, then sentence-pack only overlong items."""
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    n_in = 0
    n_split = 0
    for raw in context_items:
        item = str(raw or "").strip()
        if not item:
            continue
        n_in += 1
        if item in seen:
            continue
        seen.add(item)
        parts = passages_from_context_item(item, max_tokens=max_tokens)
        if len(parts) > 1:
            n_split += 1
        rows.extend(parts)
    stats = {
        "n_context_seen": n_in,
        "n_context_unique": len(seen),
        "n_unique_overlong_split": n_split,
        "n_passages": len(rows),
        "max_content_tokens": max_tokens,
    }
    return rows, stats


def chunk_corpus(
    documents: list[str],
    *,
    encoding_name: str = "cl100k_base",
    chunk_tokens: int = BGE_MAX_CONTENT_TOKENS,
    overlap_tokens: int = 0,
) -> list[str]:
    """Sentence-pack each document to *chunk_tokens*. ``overlap_tokens`` is ignored."""
    del encoding_name, overlap_tokens
    out: list[str] = []
    for doc in documents:
        out.extend(pack_text_to_max_tokens(str(doc or ""), max_tokens=max(1, int(chunk_tokens))))
    return out

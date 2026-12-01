"""Unified retrieval bag for eval dumps.

Metrics core only reads ``retrieved_passages``. Adapters (online evaluate / normalize)
fill that field; this module also reconstructs it from dump text when needed.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.eval.metrics.retrieval_metrics import dedupe_passage_texts

# Protocol field. Metrics core only reads ``retrieved_passages``.
_BAG_KEYS = ("retrieved_passages",)

_INFO_BLOCK_RE = re.compile(
    r"<(?:information|documents)>(.*?)</(?:information|documents)>",
    re.DOTALL | re.IGNORECASE,
)
_DOC_BLOCK_RE = re.compile(
    r"Doc\s+\d+\(Title:\s*(.+?)\)\s*(.*?)(?=(?:Doc\s+\d+\(Title:)|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_DOC_COLON_BLOCK_RE = re.compile(
    r"Doc\s+\d+:\s*(.*?)(?=(?:Doc\s+\d+:)|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_PK_BLOCK_START_RE = re.compile(r"^`p_\d+`\s*\(Title:", re.MULTILINE)
_INDEX_PREFIX_RE = re.compile(r"^\d+:")
_RETRIEVAL_ERROR_MARKERS = (
    "no search results found",
    "search request failed",
    "unknown api state",
    "error processing search results",
    "search error:",
)


def _as_passage_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _strip_index_prefix(text: str) -> str:
    text = text.strip()
    match = _INDEX_PREFIX_RE.match(text)
    return text[match.end() :].lstrip() if match else text


def normalize_passage_list(value: Any) -> list[str]:
    """Dedupe and strip dense-rank prefixes (``1: ...``)."""
    return dedupe_passage_texts([_strip_index_prefix(p) for p in _as_passage_list(value)])


def passage_bag_from_row(row: dict[str, Any]) -> list[str]:
    """Read the protocol bag; never parses method-specific text."""
    for key in _BAG_KEYS:
        bag = normalize_passage_list(row.get(key))
        if bag:
            return bag
    return []


def _unwrap_information_payload(text: str) -> str:
    raw = (text or "").strip()
    if not raw or not raw.startswith("{"):
        return raw
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if isinstance(payload, dict):
        if "result" in payload:
            return str(payload.get("result") or "").strip()
        if "results" in payload and isinstance(payload["results"], list):
            parts = [str(item).strip() for item in payload["results"] if str(item).strip()]
            return "\n".join(parts)
    return raw


def _is_retrieval_error(text: str) -> bool:
    lower = (text or "").strip().lower()
    return bool(lower) and any(marker in lower for marker in _RETRIEVAL_ERROR_MARKERS)


def parse_search_r1_docs(inner: str) -> list[str]:
    """Parse one ``<information>`` / ``<documents>`` body (Search-R1 / AutoRefine Doc formats)."""
    raw = _unwrap_information_payload(inner)
    if not raw or _is_retrieval_error(raw) or raw.strip() == "(none)":
        return []
    passages: list[str] = []
    for match in _DOC_BLOCK_RE.finditer(raw):
        title = match.group(1).strip()
        body = match.group(2).strip()
        if title or body:
            passages.append(f"{title}\n{body}".strip() if body else title)
    if passages:
        return passages
    for match in _DOC_COLON_BLOCK_RE.finditer(raw):
        content = match.group(1).strip()
        if content and not _is_retrieval_error(content):
            passages.append(content)
    return passages


def parse_sandgraph_pk_blocks(inner: str) -> list[str]:
    """Parse SandGraph `` `p_k` (Title: …) body `` blocks from an information inner."""
    raw = (inner or "").strip()
    if not raw or raw == "(none)":
        return []
    starts = [match.start() for match in _PK_BLOCK_START_RE.finditer(raw)]
    if not starts:
        return []
    passages: list[str] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(raw)
        chunk = raw[start:end].strip()
        chunk = re.split(r"</(?:information|documents|graph|anchor)>", chunk, maxsplit=1, flags=re.I)[0].strip()
        if chunk:
            passages.append(chunk)
    return passages


def reconstruct_retrieved_passages(*texts: str) -> list[str]:
    """Best-effort bag from dump ``input`` / ``output`` (no method name required)."""
    blob = "\n".join(str(text or "") for text in texts)
    if not blob.strip():
        return []
    passages: list[str] = []
    blocks = list(_INFO_BLOCK_RE.finditer(blob))
    if blocks:
        for match in blocks:
            inner = match.group(1)
            docs = parse_search_r1_docs(inner)
            passages.extend(docs if docs else parse_sandgraph_pk_blocks(inner))
    else:
        passages.extend(parse_sandgraph_pk_blocks(blob))
        passages.extend(parse_search_r1_docs(blob))
    return dedupe_passage_texts(passages)


def assign_retrieved_passages(row: dict[str, Any], *extra_texts: str) -> list[str]:
    """Write ``retrieved_passages`` on ``row``; reconstruct from text if the bag is empty."""
    bag = passage_bag_from_row(row)
    if not bag:
        texts = list(extra_texts)
        for key in ("output", "input"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                texts.append(value)
        bag = reconstruct_retrieved_passages(*texts)
    row["retrieved_passages"] = bag
    return bag

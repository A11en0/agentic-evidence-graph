# Copyright (c) SandGraph contributors.
"""Minimal env stub mirroring LocalGraphEnv stores used by step_advantage."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np


def fake_env_from_trajectory(
    traj: list[dict[str, Any]],
    *,
    graph_passages: list[dict[str, Any]] | None = None,
) -> SimpleNamespace:
    """Build a read-only env-like object from a SandGraph trajectory list.

    ``graph_passages`` registers passages already in the working graph (for PPR
    emb lookup) without appending history rows.
    """
    hash_id_to_text: dict[str, str] = {}
    passage_emb: dict[str, np.ndarray] = {}
    passage_ner: dict[str, list[str]] = {}
    hash_to_stable: dict[str, str] = {}
    stable_to_hash: dict[str, str] = {}
    history: list[dict[str, Any]] = []

    def _register(pid: str, text: str, emb: Any = None, ents: list | None = None) -> str:
        pid_s = str(pid).strip()
        h = stable_to_hash.get(pid_s)
        if h is None:
            h = f"hash:{pid_s}"
            stable_to_hash[pid_s] = h
            hash_to_stable[h] = pid_s
        if text:
            hash_id_to_text[h] = str(text)
        if emb is not None:
            arr = np.asarray(emb, dtype=np.float32).reshape(-1)
            if arr.size:
                passage_emb[h] = arr
        if ents is not None:
            passage_ner[h] = [str(e) for e in ents]
        return h

    for row in graph_passages or []:
        ents = row.get("ents")
        _register(
            str(row["pid"]),
            str(row.get("text") or ""),
            emb=row.get("emb"),
            ents=ents if isinstance(ents, list) else [],
        )

    for step in traj:
        if not isinstance(step, dict):
            continue
        tool = str(step.get("tool_call") or "")
        args = dict(step.get("arguments") or {})
        entry: dict[str, Any] = {"tool": tool, "arguments": args}
        if step.get("passive"):
            entry["passive"] = True

        if tool == "expand":
            ids = list(step.get("new_passage_ids") or [])
            texts = list(step.get("retrieval_passage_texts") or [])
            embs = list(step.get("retrieval_passage_embeddings") or [])
            ents = list(step.get("retrieval_passage_entities") or [])
            for i, pid in enumerate(ids):
                text = str(texts[i]) if i < len(texts) else ""
                emb = embs[i] if i < len(embs) else None
                ent = ents[i] if i < len(ents) else []
                _register(str(pid), text, emb=emb, ents=ent if isinstance(ent, list) else [])
            result: dict[str, Any] = {
                "ok": bool(step.get("ok", True)),
                "new_passage_ids": [str(p) for p in ids],
            }
            if step.get("retrieval_outcome"):
                result["retrieval_outcome"] = step["retrieval_outcome"]
            entry["result"] = result
        elif tool == "prune":
            removed = list(step.get("removed_passage_ids") or args.get("passage_ids") or [])
            entry["result"] = {
                "ok": bool(step.get("ok", True)),
                "removed_passage_ids": [str(p) for p in removed],
            }
        elif tool == "answer":
            entry["result"] = {"ok": bool(step.get("ok", True))}
        else:
            entry["result"] = {"ok": bool(step.get("ok", True))}
        history.append(entry)

    return SimpleNamespace(
        _tool_call_history=history,
        hash_id_to_text=hash_id_to_text,
        _passage_emb_by_hash=passage_emb,
        _passage_ner=passage_ner,
        _hash_to_stable_id=hash_to_stable,
        _stable_id_to_hash=stable_to_hash,
        passage_hashes=list(hash_to_stable.keys()),
    )

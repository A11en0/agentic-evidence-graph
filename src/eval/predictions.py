"""Shared eval prediction schema (online evaluate + val_only normalize).

Core fields consumed by offline metrics:

  id, question, gold_answer, pred_answer, evidence, retrieved_passages

Method-specific keys are optional and ignored by the metrics core.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.eval.passages import assign_retrieved_passages

CORE_KEYS = (
    "id",
    "question",
    "gold_answer",
    "pred_answer",
    "evidence",
    "retrieved_passages",
)

_QUESTION_RE = re.compile(r"(?:Your\s+)?Question:\s*(.+)", re.DOTALL | re.IGNORECASE)
# Chat dumps look like "user\n...\nassistant\n...". Do not split on the word
# "assistant" inside AutoRefine's "You are a helpful assistant excel..." instruction.
_ASSISTANT_ROLE_RE = re.compile(r"(?:^|\n)\s*assistant(?:\n|\s|$)", re.IGNORECASE)
_USER_ROLE_RE = re.compile(r"(?:^|\n)\s*user(?:\n|\s|$)", re.IGNORECASE)
_TRAILING_ASSISTANT_ROLE_RE = re.compile(
    r"\s+assistant(?:\s*<think>|\s*$)", re.IGNORECASE
)


def extract_question_from_search_r1_prompt(text: str) -> str | None:
    """Pull the user question from a Search-R1 / ReSearch / AutoRefine chat prompt dump.

    Search-R1-style prompts keep ``Question: ...``. ReSearch / Tree-GRPO put the
    raw question in the ``user`` turn with no prefix, so gold-only join fails on
    yes/no and other non-unique answers.
    """
    head = _ASSISTANT_ROLE_RE.split(text, maxsplit=1)[0]
    matches = list(_QUESTION_RE.finditer(head))
    if matches:
        q = matches[-1].group(1).strip()
        q = q.split("\n", 1)[0].strip()
        q = _TRAILING_ASSISTANT_ROLE_RE.split(q, maxsplit=1)[0].strip()
        if q:
            return q
    parts = _USER_ROLE_RE.split(head)
    if len(parts) >= 2:
        q = parts[-1].strip()
        q = q.split("\n", 1)[0].strip()
        q = _TRAILING_ASSISTANT_ROLE_RE.split(q, maxsplit=1)[0].strip()
        if q:
            return q
    return None


def _normalize_question_key(question: str) -> str:
    """Match keys across parquet vs prompt (prompt may append '?' via normalize_question)."""
    q = " ".join(str(question).strip().split())
    while q and q[-1] in "?.!":
        q = q[:-1].rstrip()
    return q.casefold()


def _gold_key(value: Any) -> tuple[str, ...]:
    return tuple(_as_str_list(value))


def _uid_root(uid: Any) -> str | None:
    s = str(uid or "").strip()
    if not s:
        return None
    return s.split("_", 1)[0] or None


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        s = value.strip()
        return [s] if s else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            s = str(item).strip()
            if s:
                out.append(s)
        return out
    # numpy arrays etc.
    try:
        return _as_str_list(list(value))
    except TypeError:
        s = str(value).strip()
        return [s] if s else []


def _gold_answer_field(value: Any) -> str | list[str]:
    aliases = _as_str_list(value)
    if not aliases:
        return ""
    return aliases[0] if len(aliases) == 1 else aliases


def load_parquet_question_index(parquet_path: Path) -> dict[str, dict[str, Any]]:
    """Map normalized question text → {id, question, gold_answer, evidence, dataset}."""
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    index: dict[str, dict[str, Any]] = {}
    for i in range(len(df)):
        row = df.iloc[i]
        extra = row.get("extra_info")
        if not isinstance(extra, dict):
            extra = dict(extra) if extra is not None else {}
        question = str(extra.get("question") or "").strip()
        if not question:
            prompt = row.get("prompt")
            if hasattr(prompt, "tolist"):
                prompt = prompt.tolist()
            if isinstance(prompt, (list, tuple)) and prompt:
                first = prompt[0]
                if isinstance(first, dict):
                    question = str(first.get("content") or "").strip()
        if not question:
            continue
        reward = row.get("reward_model")
        if not isinstance(reward, dict):
            reward = dict(reward) if reward is not None else {}
        gold = reward.get("ground_truth")
        if gold is None:
            gold = extra.get("golden_answers") or extra.get("answer")
        qid = str(extra.get("question_id") or extra.get("id") or f"row_{i}").strip()
        meta = {
            "id": qid,
            "question": question,
            "gold_answer": _gold_answer_field(gold),
            "evidence": _as_str_list(extra.get("evidence")),
            "dataset": str(extra.get("dataset") or "").strip() or None,
            "gold_key": _gold_key(gold),
        }
        index[_normalize_question_key(question)] = meta
    return index


def _build_gold_index(
    question_index: dict[str, dict[str, Any]],
) -> dict[tuple[str, ...], dict[str, Any]]:
    """Unique gold-tuple → meta (skip ambiguous golds)."""
    buckets: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for meta in question_index.values():
        key = meta.get("gold_key") or _gold_key(meta.get("gold_answer"))
        if not key:
            continue
        buckets.setdefault(key, []).append(meta)
    return {k: v[0] for k, v in buckets.items() if len(v) == 1}


def _pick_final_dump_rows(dump_rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group multi-turn dumps by uid-root (order preserved within each trajectory)."""
    by_root: dict[str, list[dict[str, Any]]] = {}
    orphans: list[list[dict[str, Any]]] = []
    order: list[str] = []
    for raw in dump_rows:
        root = _uid_root(raw.get("uid"))
        if root is None:
            orphans.append([raw])
            continue
        if root not in by_root:
            by_root[root] = []
            order.append(root)
        by_root[root].append(raw)
    return [by_root[r] for r in order] + orphans


def _match_question_meta(
    question: str,
    question_index: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    key = _normalize_question_key(question)
    if not key:
        return None
    meta = question_index.get(key)
    if meta is not None:
        return meta
    # Left-truncated prompts: unique prefix / containment match.
    hits = [m for k, m in question_index.items() if k.startswith(key) or key.startswith(k)]
    if len(hits) == 1:
        return hits[0]
    return None


def _resolve_meta_for_row(
    raw: dict[str, Any],
    question_index: dict[str, dict[str, Any]],
    gold_index: dict[tuple[str, ...], dict[str, Any]],
) -> dict[str, Any] | None:
    question = extract_question_from_search_r1_prompt(str(raw.get("input") or ""))
    if not question:
        question = str(raw.get("question") or "").strip() or None
    if question:
        meta = _match_question_meta(question, question_index)
        if meta is not None:
            return meta
    return gold_index.get(_gold_key(raw.get("gts")))


def normalize_val_dump_rows(
    dump_rows: list[dict[str, Any]],
    question_index: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join verl validation jsonl rows onto parquet metadata → prediction records.

    Robustness:
    - Group multi-turn dumps by uid root; take ``pred_answer`` from the last row.
    - Recover question from any turn in the group (early turns keep ``Question:``;
      late turns may be left-truncated at ``max_prompt_length``).
    - Match questions with punctuation-normalized keys (prompt may append '?').
    - Fall back to unique gold match when needed.
    """
    groups = _pick_final_dump_rows(dump_rows)
    gold_index = _build_gold_index(question_index)
    predictions: list[dict[str, Any]] = []
    missing: list[int] = []
    for i, group in enumerate(groups):
        final = group[-1]
        meta = None
        for raw in reversed(group):
            meta = _resolve_meta_for_row(raw, question_index, gold_index)
            if meta is not None:
                break
        if meta is None:
            missing.append(i)
            pred = str(final.get("pred_answer") or "").strip()
            gold = _gold_answer_field(final.get("gts"))
            q = extract_question_from_search_r1_prompt(str(final.get("input") or "")) or ""
            record: dict[str, Any] = {
                "id": str(final.get("uid") or f"dump_{i}"),
                "question": q,
                "gold_answer": gold,
                "pred_answer": pred,
                "evidence": [],
                "join_unresolved": True,
            }
        else:
            pred = str(final.get("pred_answer") or "").strip()
            gold = meta["gold_answer"]
            if not gold:
                gold = _gold_answer_field(final.get("gts"))
            record = {
                "id": meta["id"],
                "question": meta["question"],
                "gold_answer": gold,
                "pred_answer": pred,
                "evidence": list(meta["evidence"]),
            }
        for raw in reversed(group):
            copied = False
            for key in ("retrieved_passages",):
                value = raw.get(key)
                if isinstance(value, list) and any(str(item).strip() for item in value):
                    record[key] = list(value)
                    copied = True
                    break
            if copied:
                break
        assign_retrieved_passages(
            record,
            *[str(raw.get(key) or "") for raw in group for key in ("input", "output")],
        )
        if meta is not None and meta.get("dataset"):
            record["dataset"] = meta["dataset"]
        if final.get("output") is not None:
            record["output"] = final["output"]
        if "score" in final:
            record["score"] = final["score"]
        if "acc" in final:
            record["acc"] = final["acc"]
        if final.get("uid") is not None:
            record["uid"] = final["uid"]
        predictions.append(record)
    if missing:
        print(
            f"[normalize_val_dump] WARNING: {len(missing)}/{len(groups)} rows used dump "
            f"gold/pred without a parquet id (first indices: {missing[:5]}).",
            flush=True,
        )
    return predictions


def read_val_dump_jsonl(raw_dir: Path) -> list[dict[str, Any]]:
    paths = sorted(raw_dir.glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No *.jsonl under {raw_dir}")
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_i, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{line_i}: expected JSON object")
                rows.append(obj)
    return rows


def write_predictions_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_predictions_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list")
    return data


def write_run_dir(
    output_dir: Path,
    rows: list[dict[str, Any]],
    *,
    manifest: dict[str, Any] | None = None,
) -> Path:
    """Write ``predictions.json`` and optional ``run_manifest.json`` under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "predictions.json"
    write_predictions_json(out, rows)
    if manifest is not None:
        payload = {
            **manifest,
            "n_predictions": len(rows),
            "predictions_path": str(out.resolve()),
        }
        (output_dir / "run_manifest.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return out


def normalize_val_dump(
    *,
    raw_dir: Path,
    val_parquet: Path,
    output_dir: Path,
) -> Path:
    """Write ``output_dir/predictions.json`` from verl raw dump + val parquet."""
    question_index = load_parquet_question_index(val_parquet)
    dump_rows = read_val_dump_jsonl(raw_dir)
    predictions = normalize_val_dump_rows(dump_rows, question_index)
    return write_run_dir(
        output_dir,
        predictions,
        manifest={
            "raw_dir": str(raw_dir.resolve()),
            "val_parquet": str(val_parquet.resolve()),
        },
    )

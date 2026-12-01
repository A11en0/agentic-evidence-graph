#!/usr/bin/env python3
"""Prepare Graph-R1-style Bamboogle test bundle from FlashRAG HF parquet.

Pipeline (NQ-style closed corpus via wiki-18 E5 top-5)::

  1. convert   HF Question/Answer → raw/qa_test.json + test.json + test.parquet
  2. retrieve  fill each row's ``context`` via wiki-18 E5 ``POST /retrieve`` (topk=5)
  3. corpus    unique contexts → corpus.json (+ retrieval_meta / split_manifest)

Then build the eval index with BGE (same stack as the six-set table)::

  python -m src.data.build_passage_index --dataset bamboogle

Examples::

  # Format only (no HTTP)
  python -m src.data.prepare_bamboogle convert

  # Full prep (needs wiki18-e5 endpoint)
  export SEARCH_R1_RETRIEVER_URL_WIKI18_E5="http://127.0.0.1:8010/retrieve"
  python -m src.data.prepare_bamboogle all \\
    --retrieve-url "$SEARCH_R1_RETRIEVER_URL_WIKI18_E5"

  # Or step by step
  python -m src.data.prepare_bamboogle retrieve --retrieve-url http://127.0.0.1:8010/retrieve
  python -m src.data.prepare_bamboogle corpus
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_DEFAULT_HF = _REPO_ROOT / "datasets" / "bamboogle" / "test-00000-of-00001.parquet"
_DEFAULT_OUT = _REPO_ROOT / "datasets" / "graph_r1" / "bamboogle"
_DATASET = "bamboogle"
_DEFAULT_TOPK = 5
_DEFAULT_BATCH = 32


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_answer(raw: Any) -> list[str]:
    if isinstance(raw, list):
        out = [str(x).strip() for x in raw if str(x).strip()]
        return out
    text = str(raw or "").strip()
    return [text] if text else []


def _split_title_body(contents: str) -> tuple[str, str]:
    text = str(contents or "").strip()
    if not text:
        return "", ""
    if "\n" in text:
        title, body = text.split("\n", 1)
        return title.strip(), body.strip()
    return "", text


def _context_string(contents: str) -> str:
    """Store wiki hit as a single Graph-R1 context item (title\\nbody when present)."""
    title, body = _split_title_body(contents)
    if title and body:
        return f"{title}\n{body}"
    return body or title


def _parquet_rows_from_qa(qa_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for i, raw in enumerate(qa_rows):
        question = str(raw["question"]).strip()
        gold = _normalize_answer(raw.get("golden_answers") or raw.get("answer"))
        if not question or not gold:
            raise ValueError(f"empty question/answer at index={i}")
        qid = str(raw.get("id") or f"bamboogle_{i}")
        records.append(
            {
                "data_source": f"sandgraph/{_DATASET}",
                "prompt": [{"role": "user", "content": question}],
                "ability": "qa",
                "reward_model": {"style": "rule", "ground_truth": gold},
                "extra_info": {
                    "question": question,
                    "dataset": _DATASET,
                    "corpus_dataset": _DATASET,
                    "index": i,
                    "question_id": qid,
                    "split": "test",
                    "evidence": [],
                    "evidence_joined": False,
                },
            }
        )
    return records


def _test_json_from_qa(qa_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Match prepared Graph-R1 test.json shape (no context field)."""
    out: list[dict[str, Any]] = []
    for i, raw in enumerate(qa_rows):
        gold = _normalize_answer(raw.get("golden_answers") or raw.get("answer"))
        out.append(
            {
                "id": str(raw.get("id") or f"bamboogle_{i}"),
                "question": str(raw["question"]).strip(),
                "answer": gold[0] if gold else "",
                "golden_answers": gold,
                "evidence": [],
                "evidence_joined": False,
                "dataset": _DATASET,
            }
        )
    return out


def cmd_convert(*, hf_path: Path, out_dir: Path) -> None:
    if not hf_path.is_file():
        raise FileNotFoundError(f"HF parquet not found: {hf_path}")
    df = pd.read_parquet(hf_path)
    if "Question" not in df.columns or "Answer" not in df.columns:
        raise ValueError(
            f"expected columns Question/Answer, got {list(df.columns)} in {hf_path}"
        )

    qa_rows: list[dict[str, Any]] = []
    for i, row in df.iterrows():
        del i
        gold = _normalize_answer(row["Answer"])
        qa_rows.append(
            {
                "id": f"bamboogle_{len(qa_rows)}",
                "question": str(row["Question"]).strip(),
                "golden_answers": gold,
                "context": [],
                "dataset": _DATASET,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(exist_ok=True)
    _write_json(raw_dir / "qa_test.json", qa_rows)
    _write_json(out_dir / "test.json", _test_json_from_qa(qa_rows))
    pd.DataFrame(_parquet_rows_from_qa(qa_rows)).to_parquet(
        out_dir / "test.parquet", index=False
    )
    manifest = {
        "dataset": _DATASET,
        "bundle_dir": str(out_dir.resolve()),
        "source_hf_parquet": str(hf_path.resolve()),
        "n_test": len(qa_rows),
        "n_train": 0,
        "n_dev": 0,
        "split": "test-only",
        "corpus_source": "pending wiki18-e5 top-k retrieve",
        "tool": "src.data.prepare_bamboogle",
        "stage": "convert",
    }
    _write_json(out_dir / "split_manifest.json", manifest)
    print(
        f"[prepare_bamboogle/convert] n={len(qa_rows)} → {out_dir} "
        f"(raw/qa_test.json, test.json, test.parquet)",
        flush=True,
    )


def _resolve_retrieve_url(cli_url: str) -> str:
    url = (cli_url or "").strip()
    if url:
        return url
    for key in (
        "SEARCH_R1_RETRIEVER_URL_WIKI18_E5",
        "WIKI18_E5_RETRIEVE_URL",
        "SEARCH_R1_RETRIEVER_URL",
    ):
        env = os.environ.get(key, "").strip()
        if env:
            return env
    # endpoint.env style without path
    ip = os.environ.get("WIKI18_E5_HTTP_IP", "").strip()
    if ip:
        port = os.environ.get("WIKI18_E5_PORT", "8009").strip() or "8009"
        return f"http://{ip}:{port}/retrieve"
    raise SystemExit(
        "Need --retrieve-url or set SEARCH_R1_RETRIEVER_URL_WIKI18_E5."
    )


def _post_retrieve(
    client: httpx.Client,
    url: str,
    queries: list[str],
    *,
    topk: int,
) -> list[list[dict[str, Any]]]:
    resp = client.post(
        url,
        json={
            "queries": queries,
            "topk": topk,
            "return_scores": True,
            "return_embeddings": False,
        },
        timeout=httpx.Timeout(300.0, connect=30.0),
    )
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("result")
    if not isinstance(rows, list):
        raise RuntimeError(f"unexpected /retrieve response keys={list(payload)}")
    if len(rows) != len(queries):
        raise RuntimeError(
            f"/retrieve returned {len(rows)} rows for {len(queries)} queries"
        )
    return rows


def cmd_retrieve(
    *,
    out_dir: Path,
    retrieve_url: str,
    topk: int,
    batch_size: int,
) -> None:
    qa_path = out_dir / "raw" / "qa_test.json"
    if not qa_path.is_file():
        raise FileNotFoundError(f"missing {qa_path}; run: prepare_bamboogle convert")
    qa_rows: list[dict[str, Any]] = _load_json(qa_path)
    url = _resolve_retrieve_url(retrieve_url)
    print(
        f"[prepare_bamboogle/retrieve] n={len(qa_rows)} topk={topk} url={url}",
        flush=True,
    )

    t0 = time.perf_counter()
    with httpx.Client() as client:
        # cheap health if available
        health = url.rsplit("/", 1)[0] + "/health"
        try:
            h = client.get(health, timeout=10.0)
            print(f"[prepare_bamboogle/retrieve] health {h.status_code} {health}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[prepare_bamboogle/retrieve] health skip ({exc!r})", flush=True)

        for start in range(0, len(qa_rows), batch_size):
            batch = qa_rows[start : start + batch_size]
            queries = [str(r["question"]) for r in batch]
            hits_batch = _post_retrieve(client, url, queries, topk=topk)
            for row, hits in zip(batch, hits_batch, strict=True):
                contexts: list[str] = []
                meta_hits: list[dict[str, Any]] = []
                for hit in hits or []:
                    if not isinstance(hit, dict):
                        continue
                    doc = hit.get("document") or {}
                    contents = str(doc.get("contents") or "").strip()
                    if not contents:
                        continue
                    ctx = _context_string(contents)
                    if not ctx or ctx in contexts:
                        continue
                    contexts.append(ctx)
                    meta_hits.append(
                        {
                            "score": float(hit.get("score") or 0.0),
                            "hash_id": doc.get("hash_id"),
                            "id": doc.get("id"),
                        }
                    )
                row["context"] = contexts
                row["retrieval"] = {
                    "topk": topk,
                    "n_hits": len(contexts),
                    "hits": meta_hits,
                }
            print(
                f"[prepare_bamboogle/retrieve] "
                f"{min(start + batch_size, len(qa_rows))}/{len(qa_rows)}",
                flush=True,
            )

    _write_json(qa_path, qa_rows)
    # Keep test.json / parquet in sync (still no context in those files).
    _write_json(out_dir / "test.json", _test_json_from_qa(qa_rows))
    pd.DataFrame(_parquet_rows_from_qa(qa_rows)).to_parquet(
        out_dir / "test.parquet", index=False
    )

    empty = sum(1 for r in qa_rows if not r.get("context"))
    meta = {
        "retrieve_url": url,
        "topk": topk,
        "batch_size": batch_size,
        "n_questions": len(qa_rows),
        "n_empty_context": empty,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "retriever": "wiki18-e5",
        "note": (
            "Graph-R1 GitHub #16: no-context datasets use top-5 wiki chunks. "
            "Encoder for pool construction is E5; closed-corpus eval index uses BGE."
        ),
    }
    _write_json(out_dir / "retrieval_meta.json", meta)
    print(
        f"[prepare_bamboogle/retrieve] done empty_context={empty}/{len(qa_rows)} "
        f"meta={out_dir / 'retrieval_meta.json'}",
        flush=True,
    )


def cmd_corpus(*, out_dir: Path) -> None:
    from src.common.chunking import unique_context_passages

    qa_path = out_dir / "raw" / "qa_test.json"
    if not qa_path.is_file():
        raise FileNotFoundError(f"missing {qa_path}")
    qa_rows: list[dict[str, Any]] = _load_json(qa_path)
    if any(not r.get("context") for r in qa_rows):
        n_empty = sum(1 for r in qa_rows if not r.get("context"))
        raise SystemExit(
            f"{n_empty}/{len(qa_rows)} rows have empty context; run retrieve first"
        )

    items: list[str] = []
    for r in qa_rows:
        for c in r.get("context") or []:
            items.append(str(c))

    corpus_rows, stats = unique_context_passages(items)
    _write_json(out_dir / "corpus.json", corpus_rows)

    manifest_path = out_dir / "split_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = _load_json(manifest_path)
        except json.JSONDecodeError:
            manifest = {}
    if not isinstance(manifest, dict):
        manifest = {}
    manifest.update(
        {
            "dataset": _DATASET,
            "bundle_dir": str(out_dir.resolve()),
            "n_test": len(qa_rows),
            "n_train": 0,
            "n_dev": 0,
            "n_context_unique": stats["n_context_unique"],
            "n_unique_overlong_split": stats["n_unique_overlong_split"],
            "n_corpus_chunks": stats["n_passages"],
            "corpus_source": (
                "wiki18-e5 top-5 contexts from raw/qa_test.json "
                "(unique + overlong sentence-pack); eval index via BGE"
            ),
            "index_hint": (
                "python -m src.data.build_passage_index --dataset bamboogle "
                "# requires BGE embed :26000"
            ),
            "tool": "src.data.prepare_bamboogle",
            "stage": "corpus",
        }
    )
    _write_json(manifest_path, manifest)
    print(
        f"[prepare_bamboogle/corpus] unique_ctx={stats['n_context_unique']} "
        f"passages={stats['n_passages']} → {out_dir / 'corpus.json'}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("convert", "retrieve", "corpus", "all"),
        help="Pipeline stage (all = convert → retrieve → corpus).",
    )
    parser.add_argument(
        "--hf-parquet",
        type=Path,
        default=_DEFAULT_HF,
        help=f"FlashRAG/HF bamboogle parquet (default: {_DEFAULT_HF}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_DEFAULT_OUT,
        help=f"Output bundle dir (default: {_DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--retrieve-url",
        default="",
        help="wiki18 E5 POST /retrieve URL (or set SEARCH_R1_RETRIEVER_URL_WIKI18_E5).",
    )
    parser.add_argument("--topk", type=int, default=_DEFAULT_TOPK)
    parser.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH)
    args = parser.parse_args(argv)

    out_dir = args.out_dir.expanduser().resolve()
    hf_path = args.hf_parquet.expanduser().resolve()

    if args.stage in ("convert", "all"):
        cmd_convert(hf_path=hf_path, out_dir=out_dir)
    if args.stage in ("retrieve", "all"):
        cmd_retrieve(
            out_dir=out_dir,
            retrieve_url=args.retrieve_url,
            topk=int(args.topk),
            batch_size=int(args.batch_size),
        )
    if args.stage in ("corpus", "all"):
        cmd_corpus(out_dir=out_dir)


if __name__ == "__main__":
    main()

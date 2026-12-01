#!/usr/bin/env python3
"""Build ``datasets/graph_r1_test_set_500``: 500-question closed-corpus eval packs.

Stages::

  sample     official test/dev pools → 500 QA rows (+ multi-hop context)
  retrieve   NQ / PopQA / TriviaQA: wiki-18 E5 top-5 → context
  corpus     unique(Graph-R1 train contexts ∪ new-test contexts) → corpus.json
  export     test.json / test.parquet (+ symlink train from graph_r1)
  all        sample → retrieve → corpus → export

Bamboogle is not resampled (pool is only 125); symlink
``datasets/graph_r1/bamboogle`` into the n500 root instead. Official downloads
live under ``datasets/graph_r1_test_set_500/official_test_set/`` (see README).

Examples::

  python -m src.data.prepare_graph_r1_test_set_500 sample
  export SEARCH_R1_RETRIEVER_URL_WIKI18_E5="http://127.0.0.1:8010/retrieve"
  python -m src.data.prepare_graph_r1_test_set_500 retrieve \\
    --retrieve-url "$SEARCH_R1_RETRIEVER_URL_WIKI18_E5"
  python -m src.data.prepare_graph_r1_test_set_500 corpus
  python -m src.data.prepare_graph_r1_test_set_500 export
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.chunking import unique_context_passages  # noqa: E402
from src.data.prepare_graph_r1 import (  # noqa: E402
    _evidence_hotpot_style,
    _evidence_musique,
    _normalize_answers,
)

_OUT_ROOT = _REPO_ROOT / "datasets" / "graph_r1_test_set_500"
_OFFICIAL = _OUT_ROOT / "official_test_set"
_GRAPH_R1 = _REPO_ROOT / "datasets" / "graph_r1"
_GRAPH_R1_RELEASE = _REPO_ROOT / "datasets" / "graph_r1_official_release"
_SEED = 42
_N = 500
_TOPK = 5
_BATCH = 32

DATASETS = (
    "hotpotqa",
    "2wikimultihopqa",
    "musique",
    "nq",
    "popqa",
    "triviaqa",
)
_RETRIEVE_DATASETS = ("nq", "popqa", "triviaqa")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _norm_q(q: str) -> str:
    return " ".join(str(q or "").strip().lower().split())


def _graph_r1_train_questions(bundle: str, release_name: str) -> set[str]:
    """Questions to exclude (Graph-R1 5120 train + existing 128 test)."""
    out: set[str] = set()
    for split, name in (
        ("train", "qa_train.json"),
        ("test", "qa_test.json"),
        ("dev", "qa_dev.json"),
    ):
        raw = _GRAPH_R1_RELEASE / release_name / "raw" / name
        if not raw.is_file():
            continue
        for row in _load_json(raw):
            if isinstance(row, dict):
                nq = _norm_q(str(row.get("question") or ""))
                if nq:
                    out.add(nq)
    # also prepared train/test json
    for fname in ("train.json", "test.json", "dev.json"):
        p = _GRAPH_R1 / bundle / fname
        if not p.is_file():
            continue
        for row in _load_json(p):
            if isinstance(row, dict):
                nq = _norm_q(str(row.get("question") or ""))
                if nq:
                    out.add(nq)
    return out


def _hotpot_context_strings(official: dict[str, Any]) -> list[str]:
    items: list[str] = []
    for block in official.get("context") or []:
        if not isinstance(block, (list, tuple)) or len(block) != 2:
            continue
        title, sentences = block
        if not isinstance(title, str) or not isinstance(sentences, list):
            continue
        body = " ".join(str(s).strip() for s in sentences if str(s).strip())
        if not body:
            continue
        items.append(f'"{title}"\n{body}' if title.strip() else body)
    return items


def _musique_context_strings(official: dict[str, Any]) -> list[str]:
    items: list[str] = []
    for para in official.get("paragraphs") or []:
        if not isinstance(para, dict):
            continue
        title = str(para.get("title") or "").strip()
        text = str(para.get("paragraph_text") or "").strip()
        if not text:
            continue
        items.append(f'"{title}"\n{text}' if title else text)
    return items


def _sample_indices(n_pool: int, n_take: int, *, seed: int, banned: set[int] | None = None) -> list[int]:
    banned = banned or set()
    rng = random.Random(seed)
    pool = [i for i in range(n_pool) if i not in banned]
    if len(pool) < n_take:
        raise RuntimeError(f"pool={len(pool)} < n_take={n_take}")
    return sorted(rng.sample(pool, n_take))


def _qa_row(
    *,
    bundle: str,
    idx: int,
    question: str,
    answers: list[str],
    evidence: list[str],
    evidence_joined: bool,
    context: list[str],
    source_id: str,
) -> dict[str, Any]:
    if not question or not answers:
        raise ValueError(f"empty q/a for {bundle} source_id={source_id}")
    return {
        "id": f"{bundle}_n500_{idx}",
        "question": question,
        "answer": answers[0],
        "golden_answers": answers,
        "evidence": evidence,
        "evidence_joined": evidence_joined,
        "dataset": bundle,
        "context": context,
        "source_id": source_id,
    }


def sample_hotpotqa(n: int = _N, seed: int = _SEED) -> list[dict[str, Any]]:
    path = _OFFICIAL / "hotpotqa" / "hotpot_dev_distractor_v1.json"
    rows = _load_json(path)
    banned_q = _graph_r1_train_questions("hotpotqa", "HotpotQA")
    eligible: list[int] = []
    for i, row in enumerate(rows):
        q = str(row.get("question") or "").strip()
        if not q or _norm_q(q) in banned_q:
            continue
        if not _hotpot_context_strings(row):
            continue
        eligible.append(i)
    pick = _sample_indices(len(eligible), n, seed=seed)
    out: list[dict[str, Any]] = []
    for j, ei in enumerate(pick):
        row = rows[eligible[ei]]
        q = str(row["question"]).strip()
        answers = _normalize_answers(row.get("answer"))
        ctx = _hotpot_context_strings(row)
        ev = _evidence_hotpot_style(row)
        out.append(
            _qa_row(
                bundle="hotpotqa",
                idx=j,
                question=q,
                answers=answers,
                evidence=ev,
                evidence_joined=bool(ev),
                context=ctx,
                source_id=str(row.get("_id") or f"hotpot_{eligible[ei]}"),
            )
        )
    return out


def sample_2wiki(n: int = _N, seed: int = _SEED) -> list[dict[str, Any]]:
    path = _OFFICIAL / "2wikimultihopqa" / "2wikimultihopqa_test.json"
    rows = _load_json(path)
    banned_q = _graph_r1_train_questions("2wikimultihopqa", "2WikiMultiHopQA")
    eligible: list[int] = []
    for i, row in enumerate(rows):
        q = str(row.get("question") or "").strip()
        if not q or _norm_q(q) in banned_q:
            continue
        if not _hotpot_context_strings(row):
            continue
        eligible.append(i)
    pick = _sample_indices(len(eligible), n, seed=seed)
    out: list[dict[str, Any]] = []
    for j, ei in enumerate(pick):
        row = rows[eligible[ei]]
        q = str(row["question"]).strip()
        answers = _normalize_answers(row.get("answer"))
        ctx = _hotpot_context_strings(row)
        ev = _evidence_hotpot_style(row)
        out.append(
            _qa_row(
                bundle="2wikimultihopqa",
                idx=j,
                question=q,
                answers=answers,
                evidence=ev,
                evidence_joined=bool(ev),
                context=ctx,
                source_id=str(row.get("_id") or f"2wiki_{eligible[ei]}"),
            )
        )
    return out


def sample_musique(n: int = _N, seed: int = _SEED) -> list[dict[str, Any]]:
    path = _OFFICIAL / "musique" / "musique_test.json"
    rows = _load_json(path)
    banned_q = _graph_r1_train_questions("musique", "Musique")
    eligible: list[int] = []
    for i, row in enumerate(rows):
        if row.get("answerable") is False:
            continue
        q = str(row.get("question") or "").strip()
        if not q or _norm_q(q) in banned_q:
            continue
        if not _musique_context_strings(row):
            continue
        eligible.append(i)
    pick = _sample_indices(len(eligible), n, seed=seed)
    out: list[dict[str, Any]] = []
    for j, ei in enumerate(pick):
        row = rows[eligible[ei]]
        q = str(row["question"]).strip()
        answers = _normalize_answers(row.get("answer_aliases") or row.get("answer"))
        if not answers:
            answers = _normalize_answers(row.get("answer"))
        ctx = _musique_context_strings(row)
        ev = _evidence_musique(row)
        out.append(
            _qa_row(
                bundle="musique",
                idx=j,
                question=q,
                answers=answers,
                evidence=ev,
                evidence_joined=bool(ev),
                context=ctx,
                source_id=str(row.get("id") or f"musique_{eligible[ei]}"),
            )
        )
    return out


def sample_nq_family(
    bundle: str,
    *,
    n: int = _N,
    seed: int = _SEED,
) -> list[dict[str, Any]]:
    release = {"nq": "NQ", "popqa": "PopQA", "triviaqa": "TriviaQA"}[bundle]
    banned_q = _graph_r1_train_questions(bundle, release)
    if bundle == "nq":
        rows = _load_json(_OFFICIAL / "nq" / "nq_test.json")
    elif bundle == "popqa":
        rows = _load_jsonl(_OFFICIAL / "popqa" / "popqa_test.jsonl")
    else:
        rows = _load_jsonl(_OFFICIAL / "triviaqa" / "triviaqa_test.jsonl")

    eligible: list[int] = []
    for i, row in enumerate(rows):
        q = str(row.get("question") or "").strip()
        if not q or _norm_q(q) in banned_q:
            continue
        answers = _normalize_answers(
            row.get("golden_answers") or row.get("answer_aliases") or row.get("answer")
        )
        if not answers:
            continue
        eligible.append(i)
    pick = _sample_indices(len(eligible), n, seed=seed)
    out: list[dict[str, Any]] = []
    for j, ei in enumerate(pick):
        row = rows[eligible[ei]]
        q = str(row["question"]).strip()
        answers = _normalize_answers(
            row.get("golden_answers") or row.get("answer_aliases") or row.get("answer")
        )
        out.append(
            _qa_row(
                bundle=bundle,
                idx=j,
                question=q,
                answers=answers,
                evidence=[],
                evidence_joined=False,
                context=[],  # filled by retrieve
                source_id=str(row.get("id") or row.get("_id") or f"{bundle}_{eligible[ei]}"),
            )
        )
    return out


_SAMPLERS = {
    "hotpotqa": sample_hotpotqa,
    "2wikimultihopqa": sample_2wiki,
    "musique": sample_musique,
    "nq": lambda n=_N, seed=_SEED: sample_nq_family("nq", n=n, seed=seed),
    "popqa": lambda n=_N, seed=_SEED: sample_nq_family("popqa", n=n, seed=seed),
    "triviaqa": lambda n=_N, seed=_SEED: sample_nq_family("triviaqa", n=n, seed=seed),
}


def cmd_sample(*, datasets: list[str], n: int, seed: int) -> None:
    for bundle in datasets:
        rows = _SAMPLERS[bundle](n=n, seed=seed)
        out_dir = _OUT_ROOT / bundle
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(out_dir / "raw" / "qa_test.json", rows)
        print(
            f"[sample] {bundle}: n={len(rows)} "
            f"with_ctx={sum(1 for r in rows if r.get('context'))} → {out_dir / 'raw' / 'qa_test.json'}",
            flush=True,
        )


def _resolve_retrieve_url(cli_url: str) -> str:
    if cli_url.strip():
        return cli_url.strip()
    for key in (
        "SEARCH_R1_RETRIEVER_URL_WIKI18_E5",
        "WIKI18_E5_RETRIEVE_URL",
        "SEARCH_R1_RETRIEVER_URL",
    ):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    ip = os.environ.get("WIKI18_E5_HTTP_IP", "").strip()
    if ip:
        port = os.environ.get("WIKI18_E5_PORT", "8009").strip() or "8009"
        return f"http://{ip}:{port}/retrieve"
    raise RuntimeError(
        "Need --retrieve-url or set SEARCH_R1_RETRIEVER_URL_WIKI18_E5."
    )


def _context_string(contents: str) -> str:
    text = str(contents or "").strip()
    if not text:
        return ""
    if "\n" in text:
        title, body = text.split("\n", 1)
        title, body = title.strip(), body.strip()
        if title and body:
            return f"{title}\n{body}"
        return body or title
    return text


def _post_retrieve(
    client: httpx.Client, url: str, queries: list[str], *, topk: int
) -> list[list[dict[str, Any]]]:
    resp = client.post(url, json={"queries": queries, "topk": topk}, timeout=180.0)
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("result") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or len(rows) != len(queries):
        raise RuntimeError(f"unexpected /retrieve response: type={type(payload)}")
    return rows


def cmd_retrieve(
    *,
    datasets: list[str],
    retrieve_url: str,
    topk: int,
    batch_size: int,
) -> None:
    url = _resolve_retrieve_url(retrieve_url)
    targets = [d for d in datasets if d in _RETRIEVE_DATASETS]
    if not targets:
        print("[retrieve] nothing to do", flush=True)
        return
    print(f"[retrieve] url={url} topk={topk} datasets={targets}", flush=True)
    with httpx.Client() as client:
        try:
            health = url.rsplit("/", 1)[0] + "/health"
            h = client.get(health, timeout=10.0)
            print(f"[retrieve] health {h.status_code} {h.text[:120]}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[retrieve] health skip ({exc!r})", flush=True)

        for bundle in targets:
            path = _OUT_ROOT / bundle / "raw" / "qa_test.json"
            rows = _load_json(path)
            t0 = time.time()
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                queries = [str(r["question"]) for r in batch]
                hits_batch = _post_retrieve(client, url, queries, topk=topk)
                for row, hits in zip(batch, hits_batch):
                    contexts: list[str] = []
                    for hit in hits or []:
                        if not isinstance(hit, dict):
                            continue
                        doc = hit.get("document") if isinstance(hit.get("document"), dict) else {}
                        contents = str(
                            (doc or {}).get("contents")
                            or hit.get("contents")
                            or hit.get("text")
                            or ""
                        ).strip()
                        ctx = _context_string(contents)
                        if ctx and ctx not in contexts:
                            contexts.append(ctx)
                    row["context"] = contexts
                    row["retrieval"] = {"n_hits": len(contexts), "topk": topk}
                print(
                    f"[retrieve] {bundle} {min(start + batch_size, len(rows))}/{len(rows)}",
                    flush=True,
                )
            empty = sum(1 for r in rows if not r.get("context"))
            _write_json(path, rows)
            meta = {
                "retrieve_url": url,
                "topk": topk,
                "batch_size": batch_size,
                "n_questions": len(rows),
                "n_empty_context": empty,
                "elapsed_s": round(time.time() - t0, 3),
                "retriever": "wiki18-e5",
            }
            _write_json(_OUT_ROOT / bundle / "retrieval_meta.json", meta)
            print(f"[retrieve] {bundle} empty={empty} → {path}", flush=True)


def _collect_train_contexts(release_name: str) -> list[str]:
    items: list[str] = []
    for fname in ("qa_train.json", "qa_dev.json"):
        path = _GRAPH_R1_RELEASE / release_name / "raw" / fname
        if not path.is_file():
            continue
        for row in _load_json(path):
            if not isinstance(row, dict):
                continue
            ctx = row.get("context")
            if not isinstance(ctx, list):
                continue
            for item in ctx:
                if isinstance(item, str) and item.strip():
                    items.append(item.strip())
    return items


def cmd_corpus(*, datasets: list[str]) -> None:
    release_map = {
        "hotpotqa": "HotpotQA",
        "2wikimultihopqa": "2WikiMultiHopQA",
        "musique": "Musique",
        "nq": "NQ",
        "popqa": "PopQA",
        "triviaqa": "TriviaQA",
    }
    for bundle in datasets:
        release = release_map[bundle]
        train_ctx = _collect_train_contexts(release)
        test_rows = _load_json(_OUT_ROOT / bundle / "raw" / "qa_test.json")
        test_ctx: list[str] = []
        for row in test_rows:
            for item in row.get("context") or []:
                if isinstance(item, str) and item.strip():
                    test_ctx.append(item.strip())
        if not test_ctx:
            raise RuntimeError(
                f"{bundle}: no test contexts (run retrieve for NQ-family first)"
            )
        all_ctx = train_ctx + test_ctx
        corpus_rows, stats = unique_context_passages(all_ctx)
        out_dir = _OUT_ROOT / bundle
        _write_json(out_dir / "corpus.json", corpus_rows)
        manifest = {
            "bundle": bundle,
            "n_test": len(test_rows),
            "n_train_ctx_items": len(train_ctx),
            "n_test_ctx_items": len(test_ctx),
            "n_context_unique": stats["n_context_unique"],
            "n_corpus_chunks": stats["n_passages"],
            "n_unique_overlong_split": stats["n_unique_overlong_split"],
            "corpus_source": (
                "unique(Graph-R1 official raw qa_train(+qa_dev) context ∪ "
                "graph_r1_test_set_500 raw/qa_test.json context); "
                "sentence-pack only if embedding length > max_content_tokens"
            ),
            "seed": _SEED,
            "sample_n": _N,
            "index_hint": (
                f"python -m src.data.build_passage_index --dataset {bundle} "
                f"--datasets-root {_OUT_ROOT} --output "
                f"{out_dir / 'passage_embedding.parquet'} --skip-chunking --force"
            ),
        }
        _write_json(out_dir / "split_manifest.json", manifest)
        print(
            f"[corpus] {bundle}: train_ctx={len(train_ctx)} test_ctx={len(test_ctx)} "
            f"unique={stats['n_context_unique']} passages={stats['n_passages']}",
            flush=True,
        )


def _test_json_no_context(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "golden_answers": row["golden_answers"],
                "evidence": list(row.get("evidence") or []),
                "evidence_joined": bool(row.get("evidence_joined")),
                "dataset": row["dataset"],
                "source_id": row.get("source_id"),
            }
        )
    return out


def _parquet_from_test_json(test_rows: list[dict[str, Any]], bundle: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for i, raw in enumerate(test_rows):
        gold = list(raw["golden_answers"])
        records.append(
            {
                "data_source": f"sandgraph/{bundle}",
                "prompt": [{"role": "user", "content": raw["question"]}],
                "ability": "qa",
                "reward_model": {"style": "rule", "ground_truth": gold},
                "extra_info": {
                    "question": raw["question"],
                    "dataset": bundle,
                    "corpus_dataset": bundle,
                    "index": i,
                    "question_id": raw["id"],
                    "split": "test",
                    "evidence": list(raw.get("evidence") or []),
                    "evidence_joined": bool(raw.get("evidence_joined")),
                },
            }
        )
    return records


def cmd_export(*, datasets: list[str]) -> None:
    for bundle in datasets:
        out_dir = _OUT_ROOT / bundle
        raw_rows = _load_json(out_dir / "raw" / "qa_test.json")
        test_rows = _test_json_no_context(raw_rows)
        _write_json(out_dir / "test.json", test_rows)
        pdf = pd.DataFrame(_parquet_from_test_json(test_rows, bundle))
        pdf.to_parquet(out_dir / "test.parquet", index=False)

        # symlink train/dev from graph_r1 (same train distribution; new corpus)
        src = _GRAPH_R1 / bundle
        for name in ("train.json", "train.parquet", "dev.json", "val.parquet"):
            target = out_dir / name
            source = src / name
            if target.exists() or target.is_symlink():
                target.unlink()
            if source.is_file():
                target.symlink_to(source.resolve())
        print(
            f"[export] {bundle}: test.json/parquet n={len(test_rows)}; "
            f"symlinked train/dev from {src}",
            flush=True,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("sample", "retrieve", "corpus", "export", "all"),
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        choices=list(DATASETS),
        help="Repeatable. Default: six ×500 packs (not bamboogle; symlink that separately).",
    )
    parser.add_argument("--n", type=int, default=_N)
    parser.add_argument("--seed", type=int, default=_SEED)
    parser.add_argument("--retrieve-url", type=str, default="")
    parser.add_argument("--topk", type=int, default=_TOPK)
    parser.add_argument("--batch-size", type=int, default=_BATCH)
    args = parser.parse_args(argv)
    datasets = list(args.datasets) if args.datasets else list(DATASETS)

    if args.stage in ("sample", "all"):
        cmd_sample(datasets=datasets, n=args.n, seed=args.seed)
    if args.stage in ("retrieve", "all"):
        cmd_retrieve(
            datasets=datasets,
            retrieve_url=args.retrieve_url,
            topk=args.topk,
            batch_size=args.batch_size,
        )
    if args.stage in ("corpus", "all"):
        cmd_corpus(datasets=datasets)
    if args.stage in ("export", "all"):
        cmd_export(datasets=datasets)


if __name__ == "__main__":
    main()

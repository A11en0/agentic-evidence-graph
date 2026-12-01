#!/usr/bin/env python3
"""Convert Graph-R1 release packs into SandGraph dataset bundles.

Writes ``datasets/graph_r1/<name>/{train,dev,test,corpus}.json`` + ``split_manifest.json``
(short names: ``hotpotqa``, ``musique``, … — no ``graph_r1_`` prefix).

- QA: keep full ``golden_answers`` list; join official Hotpot / MuSiQue / 2Wiki for
  gold evidence sentences when possible (failed joins keep the sample with ``evidence=[]``).
- Corpus: unique ``context`` strings from ``raw/qa_{train,dev,test}.json`` (the packing
  atom of official ``corpus.jsonl``). Do not sliding-window mega-docs. Overlong items
  (> BGE 510 content tokens) are sentence-packed. Index with
  ``build_passage_index --skip-chunking``.

Example::

  python -m src.data.prepare_graph_r1 --dataset HotpotQA
  python -m src.data.prepare_graph_r1 --all
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from src.data.chunking import BGE_MAX_CONTENT_TOKENS, unique_context_passages

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATASETS_ROOT = _REPO_ROOT / "datasets"
_DEFAULT_GRAPH_R1_ROOT = _DEFAULT_DATASETS_ROOT / "graph_r1_official_release"

_DEFAULT_MAX_CONTENT_TOKENS = int(
    os.environ.get("SANDGRAPH_EMBED_MAX_CONTENT_TOKENS", str(BGE_MAX_CONTENT_TOKENS))
)
_QA_SPLIT_FILES = (
    ("train", "qa_train.json"),
    ("dev", "qa_dev.json"),
    ("test", "qa_test.json"),
)

# Upstream Graph-R1 folder name -> short bundle dir + optional official pools.
# Bundles live under datasets/graph_r1/<bundle>/ (classic datasets/<bundle>/ is separate).
GRAPH_R1_DATASETS: dict[str, dict[str, Any]] = {
    "HotpotQA": {
        "bundle": "hotpotqa",
        "join": "hotpot",
        "official_train": "hotpotqa_train.json",
        "official_test": "hotpotqa_test.json",
    },
    "Musique": {
        "bundle": "musique",
        "join": "musique",
        "official_train": "musique_train.json",
        "official_test": "musique_test.json",
    },
    "2WikiMultiHopQA": {
        "bundle": "2wikimultihopqa",
        "join": "hotpot",
        "official_train": "2wikimultihopqa_train.json",
        "official_test": "2wikimultihopqa_test.json",
    },
    "NQ": {"bundle": "nq", "join": None},
    "PopQA": {"bundle": "popqa", "join": None},
    "TriviaQA": {"bundle": "triviaqa", "join": None},
}


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _normalize_answers(raw: Any) -> list[str]:
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else []
    if isinstance(raw, list):
        out: list[str] = []
        for item in raw:
            s = str(item).strip()
            if s and s not in out:
                out.append(s)
        return out
    if raw is None:
        return []
    s = str(raw).strip()
    return [s] if s else []


def _evidence_hotpot_style(official: dict[str, Any]) -> list[str]:
    """Supporting-fact sentences from Hotpot / 2Wiki official rows."""
    ctx = official.get("context") or []
    title_to_sents: dict[str, list[str]] = {}
    for block in ctx:
        if not isinstance(block, (list, tuple)) or len(block) != 2:
            continue
        title, sentences = block
        if not isinstance(title, str) or not isinstance(sentences, list):
            continue
        title_to_sents[title] = [str(s).strip() for s in sentences if str(s).strip()]

    out: list[str] = []
    seen: set[str] = set()
    for fact in official.get("supporting_facts") or []:
        if not isinstance(fact, (list, tuple)) or len(fact) != 2:
            continue
        title, sidx = fact
        if not isinstance(title, str) or not isinstance(sidx, int) or isinstance(sidx, bool):
            continue
        sents = title_to_sents.get(title)
        if sents is None or sidx < 0 or sidx >= len(sents):
            continue
        span = sents[sidx]
        if span and span not in seen:
            seen.add(span)
            out.append(span)
    return out


def _evidence_musique(official: dict[str, Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for para in official.get("paragraphs") or []:
        if not isinstance(para, dict) or para.get("is_supporting") is not True:
            continue
        text = str(para.get("paragraph_text") or "").strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _build_official_index(
    datasets_root: Path,
    train_name: str | None,
    test_name: str | None,
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    search_roots = (
        datasets_root,
        datasets_root / "_legacy",
    )
    for name in (train_name, test_name):
        if not name:
            continue
        path = next(
            (root / name for root in search_roots if (root / name).is_file()),
            None,
        )
        if path is None:
            continue
        rows = _load_json(path)
        if not isinstance(rows, list):
            raise ValueError(f"Official pool must be a JSON list: {path}")
        for row in rows:
            if not isinstance(row, dict):
                continue
            q = str(row.get("question") or "").strip()
            if q and q not in index:
                index[q] = row
    return index


def _convert_qa_split(
    rows: list[dict[str, Any]],
    *,
    bundle: str,
    join_kind: str | None,
    official_by_q: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out: list[dict[str, Any]] = []
    stats = {"n": 0, "joined": 0, "evidence_nonempty": 0}
    for i, raw in enumerate(rows):
        question = str(raw.get("question") or "").strip()
        answers = _normalize_answers(raw.get("golden_answers"))
        if not question or not answers:
            raise ValueError(f"QA row {i}: need non-empty question and golden_answers")

        evidence: list[str] = []
        joined = False
        if join_kind and question in official_by_q:
            official = official_by_q[question]
            if join_kind == "hotpot":
                evidence = _evidence_hotpot_style(official)
            elif join_kind == "musique":
                evidence = _evidence_musique(official)
            else:
                raise ValueError(f"Unknown join kind: {join_kind!r}")
            joined = True

        stats["n"] += 1
        if joined:
            stats["joined"] += 1
        if evidence:
            stats["evidence_nonempty"] += 1

        row: dict[str, Any] = {
            "id": f"{bundle}_{i}",
            "question": question,
            "answer": answers[0],
            "golden_answers": answers,
            "evidence": evidence,
            "evidence_joined": joined,
            "dataset": bundle,
        }
        out.append(row)
    return out, stats


def _collect_qa_context_items(src_dir: Path) -> list[str]:
    items: list[str] = []
    for _split, filename in _QA_SPLIT_FILES:
        qa_path = src_dir / "raw" / filename
        rows = _load_json(qa_path)
        if not isinstance(rows, list):
            raise ValueError(f"{qa_path} must be a JSON list")
        for i, raw in enumerate(rows):
            if not isinstance(raw, dict):
                raise ValueError(f"{qa_path}[{i}] must be an object")
            ctx = raw.get("context")
            if not isinstance(ctx, list):
                raise ValueError(f"{qa_path}[{i}]: context must be a list")
            for item in ctx:
                if isinstance(item, str) and item.strip():
                    items.append(item.strip())
    return items


def prepare_one(
    source_name: str,
    *,
    graph_r1_root: Path,
    datasets_root: Path,
    output_root: Path | None = None,
    skip_corpus: bool = False,
    max_content_tokens: int = _DEFAULT_MAX_CONTENT_TOKENS,
) -> Path:
    if source_name not in GRAPH_R1_DATASETS:
        raise ValueError(
            f"Unknown Graph-R1 dataset {source_name!r}; "
            f"choose from {sorted(GRAPH_R1_DATASETS)}"
        )
    meta = GRAPH_R1_DATASETS[source_name]
    bundle: str = meta["bundle"]
    src_dir = graph_r1_root / source_name
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing Graph-R1 source dir: {src_dir}")

    out_dir = (output_root or (datasets_root / "graph_r1")) / bundle
    out_dir.mkdir(parents=True, exist_ok=True)

    official_by_q: dict[str, dict[str, Any]] = {}
    join_kind = meta.get("join")
    if join_kind:
        official_by_q = _build_official_index(
            datasets_root,
            meta.get("official_train"),
            meta.get("official_test"),
        )
        if not official_by_q:
            print(
                f"[prepare_graph_r1] WARNING: no official pools found for {source_name}; "
                "evidence will be empty",
                flush=True,
            )

    split_stats: dict[str, dict[str, int]] = {}
    for split, filename in _QA_SPLIT_FILES:
        qa_path = src_dir / "raw" / filename
        rows = _load_json(qa_path)
        if not isinstance(rows, list):
            raise ValueError(f"{qa_path} must be a JSON list")
        converted, stats = _convert_qa_split(
            rows,
            bundle=bundle,
            join_kind=join_kind,
            official_by_q=official_by_q,
        )
        _write_json(out_dir / f"{split}.json", converted)
        split_stats[split] = stats
        print(
            f"[prepare_graph_r1] {bundle}/{split}.json "
            f"n={stats['n']} joined={stats['joined']} "
            f"evidence_nonempty={stats['evidence_nonempty']}",
            flush=True,
        )

    n_chunks: int | None = None
    corpus_stats: dict[str, Any] = {}
    if skip_corpus:
        existing_corpus = out_dir / "corpus.json"
        existing_manifest = out_dir / "split_manifest.json"
        if existing_corpus.is_file():
            n_chunks = len(_load_json(existing_corpus))
        if existing_manifest.is_file():
            old = _load_json(existing_manifest)
            if isinstance(old, dict) and n_chunks is None:
                n_chunks = old.get("n_corpus_chunks")
        print(f"[prepare_graph_r1] skip corpus rewrite (chunks={n_chunks})", flush=True)
    else:
        if max_content_tokens < 1:
            raise ValueError(f"max_content_tokens must be >= 1, got {max_content_tokens}")
        context_items = _collect_qa_context_items(src_dir)
        corpus_rows, corpus_stats = unique_context_passages(
            context_items,
            max_tokens=max_content_tokens,
        )
        n_chunks = len(corpus_rows)
        _write_json(out_dir / "corpus.json", corpus_rows)
        print(
            f"[prepare_graph_r1] {bundle}/corpus.json "
            f"unique_ctx={corpus_stats['n_context_unique']} "
            f"passages={n_chunks} overlong_split={corpus_stats['n_unique_overlong_split']} "
            f"(max_content_tokens={max_content_tokens})",
            flush=True,
        )

    manifest = {
        "bundle": bundle,
        "release_name": source_name,
        "release_dir": str(src_dir.resolve()),
        "chunk_token_size": (
            max_content_tokens if not skip_corpus else corpus_stats.get("max_content_tokens")
        ),
        "chunk_overlap_token_size": 0,
        "max_content_tokens": (
            max_content_tokens if not skip_corpus else corpus_stats.get("max_content_tokens")
        ),
        "n_context_unique": corpus_stats.get("n_context_unique"),
        "n_unique_overlong_split": corpus_stats.get("n_unique_overlong_split"),
        "corpus_source": (
            "unique raw/qa_{train,dev,test}.json context items; "
            "sentence-pack only if embedding length > max_content_tokens"
        ),
        "corpus_titles": "first line of wiki-18/2Wiki context items; empty for Hotpot/MuSiQue",
        "golden_answers": "full list retained; answer=golden_answers[0] for display",
        "evidence_join": join_kind,
        "official_index_size": len(official_by_q),
        "n_train": split_stats["train"]["n"],
        "n_dev": split_stats["dev"]["n"],
        "n_test": split_stats["test"]["n"],
        "n_corpus_chunks": n_chunks,
        "train_join": split_stats["train"],
        "dev_join": split_stats["dev"],
        "test_join": split_stats["test"],
        "index_hint": (
            f"python -m src.data.export_graph_r1_parquet --dataset {bundle}; "
            f"python -m src.data.build_passage_index "
            f"--dataset {bundle} --skip-chunking"
        ),
    }
    if skip_corpus:
        existing_manifest = out_dir / "split_manifest.json"
        if existing_manifest.is_file():
            old = _load_json(existing_manifest)
            if isinstance(old, dict):
                for key in (
                    "chunk_token_size",
                    "chunk_overlap_token_size",
                    "max_content_tokens",
                    "n_context_unique",
                    "n_unique_overlong_split",
                    "corpus_source",
                    "corpus_titles",
                    "release_name",
                    "release_dir",
                ):
                    if key in old:
                        manifest[key] = old[key]
                if "release_name" not in manifest and "graph_r1_source" in old:
                    manifest["release_name"] = old["graph_r1_source"]
                if "release_dir" not in manifest and "graph_r1_dir" in old:
                    manifest["release_dir"] = old["graph_r1_dir"]
    _write_json(out_dir / "split_manifest.json", manifest)
    print(f"[prepare_graph_r1] wrote {out_dir}", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        choices=sorted(GRAPH_R1_DATASETS),
        help="Graph-R1 source name (repeatable). Default: all when --all.",
    )
    parser.add_argument("--all", action="store_true", help="Convert every Graph-R1 dataset.")
    parser.add_argument(
        "--graph-r1-root",
        type=Path,
        default=_DEFAULT_GRAPH_R1_ROOT,
        help="Directory containing HotpotQA/, Musique/, ... (default: datasets/graph_r1_official_release).",
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=_DEFAULT_DATASETS_ROOT,
        help="Repo datasets root (official pools + default output parent).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Parent for short-name bundles (default: --datasets-root/graph_r1).",
    )
    parser.add_argument(
        "--skip-corpus",
        action="store_true",
        help="Rewrite QA JSON only; keep existing corpus.json.",
    )
    parser.add_argument(
        "--max-content-tokens",
        type=int,
        default=_DEFAULT_MAX_CONTENT_TOKENS,
        help=(
            f"BGE content-token cap for rare overlong contexts "
            f"(default {_DEFAULT_MAX_CONTENT_TOKENS}; env SANDGRAPH_EMBED_MAX_CONTENT_TOKENS). "
            "Ignored with --skip-corpus."
        ),
    )
    args = parser.parse_args(argv)

    if args.all:
        names = list(GRAPH_R1_DATASETS)
    elif args.datasets:
        names = list(dict.fromkeys(args.datasets))
    else:
        parser.error("pass --dataset NAME and/or --all")

    for name in names:
        prepare_one(
            name,
            graph_r1_root=args.graph_r1_root.resolve(),
            datasets_root=args.datasets_root.resolve(),
            output_root=args.output_root.resolve() if args.output_root else None,
            skip_corpus=args.skip_corpus,
            max_content_tokens=args.max_content_tokens,
        )


if __name__ == "__main__":
    main()

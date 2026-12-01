#!/usr/bin/env python3
"""Mix Graph-R1 closed-pool bundles into one train corpus.

Default (unchanged)::

  datasets/graph_r1/hotpotqa_musique/{train,dev,test,corpus}.json

Also supports NQ + HotpotQA::

  python -m src.data.prepare_graph_r1_mix \\
    --bundle nq_hotpotqa --sources nq,hotpotqa --concat-index

Per-row ``dataset`` tags are kept so training can log
``rollout/em/{dataset}/mean``.

Eval should keep using the original per-dataset test + index. The mixed
``test.json`` is written for completeness and is not the intended eval split.

Never overwrites single-source bundles (nq / hotpotqa / musique / …).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATASETS_ROOT = _REPO_ROOT / "datasets"
_DEFAULT_OUTPUT_ROOT = _DEFAULT_DATASETS_ROOT / "graph_r1"

DEFAULT_BUNDLE = "hotpotqa_musique"
DEFAULT_SOURCES = ("hotpotqa", "musique")
# Accept previously prepared prefixed dirs when short names are absent.
_LEGACY_SOURCE_ALIASES = {
    "hotpotqa": ("hotpotqa", "graph_r1_hotpotqa"),
    "musique": ("musique", "graph_r1_musique"),
    "nq": ("nq", "graph_r1_nq"),
    "2wikimultihopqa": ("2wikimultihopqa", "graph_r1_2wikimultihopqa"),
    "popqa": ("popqa", "graph_r1_popqa"),
    "triviaqa": ("triviaqa", "graph_r1_triviaqa"),
}
DEFAULT_SEED = 42
_SPLIT_SEED_OFFSET = {"train": 0, "dev": 1, "test": 2}


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path} must be a JSON list")
    return rows


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _shuffle(rows: list[dict[str, Any]], *, seed: int) -> list[dict[str, Any]]:
    out = list(rows)
    random.Random(seed).shuffle(out)
    return out


def _parse_sources(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_SOURCES
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",")]
    else:
        parts = [str(p).strip() for p in raw]
    sources = tuple(p for p in parts if p)
    if len(sources) < 2:
        raise ValueError(f"need at least two sources, got {sources!r}")
    return sources


def _resolve_source_dir(datasets_root: Path, source: str) -> Path:
    names = _LEGACY_SOURCE_ALIASES.get(source, (source,))
    candidates: list[Path] = []
    for name in names:
        candidates.extend(
            (
                datasets_root / "graph_r1" / name,
                datasets_root / name,
            )
        )
    for path in candidates:
        if (path / "train.json").is_file():
            return path
    raise FileNotFoundError(
        f"missing source bundle {source!r}; tried: "
        + ", ".join(str(c) for c in candidates)
    )


def _assert_safe_output(
    output_dir: Path,
    *,
    datasets_root: Path,
    sources: Sequence[str],
    allow_overwrite: bool,
) -> None:
    """Refuse writing into a source/single-dataset dir; require --force to overwrite a mix."""
    resolved = output_dir.resolve()
    blocked: set[Path] = set()
    for source in sources:
        blocked.add(_resolve_source_dir(datasets_root, source).resolve())
    for name in ("hotpotqa", "musique", "nq", "2wikimultihopqa", "popqa", "triviaqa"):
        for root in (datasets_root / "graph_r1" / name, datasets_root / name):
            if root.is_dir():
                blocked.add(root.resolve())
    if resolved in blocked:
        raise RuntimeError(
            f"refusing to write mix into source/protected dir: {resolved}. "
            "Pick a new --bundle / --output-dir."
        )
    if not allow_overwrite and (resolved / "train.json").is_file():
        raise RuntimeError(
            f"refusing to overwrite existing mix {resolved} without --force"
        )


def _mix_qa(
    datasets_root: Path,
    sources: Sequence[str],
    split: str,
    *,
    seed: int,
    shuffle: bool,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for source in sources:
        path = _resolve_source_dir(datasets_root, source) / f"{split}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}")
        rows = _load_json_list(path)
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"{path}[{i}] is not an object")
            tagged = dict(row)
            tagged["dataset"] = source
            merged.append(tagged)
    return _shuffle(merged, seed=seed) if shuffle else merged


def _mix_corpus(
    datasets_root: Path,
    sources: Sequence[str],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    n_dup = 0
    for source in sources:
        path = _resolve_source_dir(datasets_root, source) / "corpus.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}")
        rows = _load_json_list(path)
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"{path}[{i}] is not an object")
            text = str(row.get("text") or "").strip()
            if not text:
                raise ValueError(f"{path}[{i}] missing text")
            key = (source, text)
            if key in seen:
                n_dup += 1
                continue
            seen.add(key)
            item = dict(row)
            item["source_dataset"] = source
            item["chunk_id"] = f"{source}::{i}"
            merged.append(item)
    if n_dup:
        print(
            f"[prepare_graph_r1_mix] skipped {n_dup} duplicate (source, text) corpus rows",
            flush=True,
        )
    return merged


def concat_passage_indexes(
    *,
    index_root: Path,
    sources: Sequence[str],
    output: Path,
) -> dict[str, Any]:
    import pandas as pd

    frames = []
    per_source: dict[str, int] = {}
    for source in sources:
        candidates = (
            index_root / source / "passage_embedding.parquet",
            index_root / f"graph_r1_{source}" / "passage_embedding.parquet",
        )
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(
                f"missing passage index for {source!r}. Tried: "
                + ", ".join(str(c) for c in candidates)
                + ". Build single-dataset indexes first, or omit --concat-index "
                "and run build_passage_index on the mixed corpus."
            )
        df = pd.read_parquet(path)
        per_source[source] = int(len(df))
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)
    n_before = int(len(merged))
    merged = merged.drop_duplicates(subset=["hash_id"], keep="first")
    n_dropped = n_before - int(len(merged))
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output, index=False)
    stats = {
        "output": str(output.resolve()),
        "n_rows": int(len(merged)),
        "n_hash_id_dropped": n_dropped,
        "per_source": per_source,
        "columns": list(merged.columns),
    }
    print(
        f"[prepare_graph_r1_mix] index {output} rows={stats['n_rows']} "
        f"dropped_hash={n_dropped} sources={per_source}",
        flush=True,
    )
    return stats


def prepare_mix(
    *,
    datasets_root: Path,
    output_dir: Path,
    bundle: str = DEFAULT_BUNDLE,
    sources: Sequence[str] = DEFAULT_SOURCES,
    seed: int = DEFAULT_SEED,
    concat_index: bool = False,
    index_root: Path | None = None,
    index_output: Path | None = None,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    sources = tuple(sources)
    if len(sources) < 2:
        raise ValueError(f"need at least two sources, got {sources!r}")
    _assert_safe_output(
        output_dir,
        datasets_root=datasets_root,
        sources=sources,
        allow_overwrite=allow_overwrite,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, Any] = {}
    for split, shuffle in (("train", True), ("dev", True), ("test", True)):
        rows = _mix_qa(
            datasets_root,
            sources,
            split,
            seed=seed + _SPLIT_SEED_OFFSET[split],
            shuffle=shuffle,
        )
        _write_json(output_dir / f"{split}.json", rows)
        counts[split] = dict(Counter(str(r.get("dataset")) for r in rows))
        counts[f"n_{split}"] = len(rows)
        print(
            f"[prepare_graph_r1_mix] {split}.json n={len(rows)} by_dataset={counts[split]}",
            flush=True,
        )

    corpus = _mix_corpus(datasets_root, sources)
    _write_json(output_dir / "corpus.json", corpus)
    corpus_by = dict(Counter(str(r.get("source_dataset")) for r in corpus))
    print(
        f"[prepare_graph_r1_mix] corpus.json n={len(corpus)} by_dataset={corpus_by}",
        flush=True,
    )

    # Inherit corpus packing metadata from sources (must match).
    max_content_tokens = None
    for source in sources:
        man_path = _resolve_source_dir(datasets_root, source) / "split_manifest.json"
        if not man_path.is_file():
            continue
        man_obj = json.loads(man_path.read_text(encoding="utf-8"))
        if not isinstance(man_obj, dict):
            continue
        cts = man_obj.get("max_content_tokens", man_obj.get("chunk_token_size"))
        if max_content_tokens is None:
            max_content_tokens = cts
        elif cts != max_content_tokens:
            print(
                f"[prepare_graph_r1_mix] WARNING: max_content_tokens mismatch "
                f"{source}={cts} vs {max_content_tokens}",
                flush=True,
            )

    index_stats = None
    if concat_index:
        idx_root = index_root or _DEFAULT_OUTPUT_ROOT
        idx_out = index_output or (idx_root / bundle / "passage_embedding.parquet")
        index_stats = concat_passage_indexes(
            index_root=idx_root,
            sources=sources,
            output=idx_out,
        )

    source_tag = "|".join(sources)
    manifest = {
        "bundle": bundle,
        "sources": list(sources),
        "seed": seed,
        "max_content_tokens": max_content_tokens,
        "chunk_token_size": max_content_tokens,
        "chunk_overlap_token_size": 0,
        "corpus_source": (
            "union of source unique QA context passages (already retrieval-sized)"
        ),
        "n_train": counts["n_train"],
        "n_dev": counts["n_dev"],
        "n_test": counts["n_test"],
        "n_corpus_chunks": len(corpus),
        "train_by_dataset": counts["train"],
        "dev_by_dataset": counts["dev"],
        "test_by_dataset": counts["test"],
        "corpus_by_dataset": corpus_by,
        "eval_note": (
            "Use original per-dataset test.json + passage_embedding.parquet for reported eval. "
            "This bundle's test.json is unused."
        ),
        "metric_note": (
            f"Keep per-row dataset={source_tag} so export_graph_r1_parquet writes "
            "data_source=sandgraph/<source> and rollout logs em/{source}/mean."
        ),
        "index_concat": index_stats,
        "index_hint": (
            f"python -m src.data.export_graph_r1_parquet --dataset {bundle}; "
            "Prefer --concat-index (reuse embeddings from source parquets). "
            "Or: python -m src.data.build_passage_index "
            f"--dataset {bundle} --skip-chunking"
        ),
    }
    _write_json(output_dir / "split_manifest.json", manifest)
    print(f"[prepare_graph_r1_mix] wrote {output_dir}", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=_DEFAULT_DATASETS_ROOT)
    parser.add_argument(
        "--bundle",
        default=DEFAULT_BUNDLE,
        help=f"Output bundle name under datasets/graph_r1/ (default: {DEFAULT_BUNDLE})",
    )
    parser.add_argument(
        "--sources",
        default=",".join(DEFAULT_SOURCES),
        help=f"Comma-separated source bundles (default: {','.join(DEFAULT_SOURCES)})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: datasets/graph_r1/<bundle>",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--concat-index",
        action="store_true",
        help="Concatenate source passage_embedding.parquet into the mix data dir.",
    )
    parser.add_argument("--index-root", type=Path, default=_DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--index-output", type=Path, default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing mix directory (never overwrites source dirs).",
    )
    args = parser.parse_args(argv)

    datasets_root = args.datasets_root.resolve()
    bundle = str(args.bundle).strip()
    sources = _parse_sources(args.sources)
    output_dir = (args.output_dir or (_DEFAULT_OUTPUT_ROOT / bundle)).resolve()
    prepare_mix(
        datasets_root=datasets_root,
        output_dir=output_dir,
        bundle=bundle,
        sources=sources,
        seed=args.seed,
        concat_index=args.concat_index,
        index_root=args.index_root.resolve(),
        index_output=args.index_output.resolve() if args.index_output else None,
        allow_overwrite=bool(args.force),
    )


if __name__ == "__main__":
    main()

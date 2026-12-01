#!/usr/bin/env python3
# Copyright (c) SandGraph contributors.
"""Offline dense corpus index (embed ``corpus.json`` → parquet).

Graph-R1 bundles are already retrieval-sized in ``prepare_graph_r1``; default is
to index rows as-is.

Default output (co-located)::

  datasets/graph_r1/<dataset>/passage_embedding.parquet

Examples::

  export EMBEDDING_MODEL=~/model/BAAI/bge-large-en-v1.5
  python -m src.data.build_passage_index --dataset hotpotqa

Training / eval only load the parquet; they do not re-encode the corpus.
Requires a running BGE vLLM pooling server (``.env`` / port 26000).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_DEFAULT_DATASETS_ROOT = _REPO_ROOT / "datasets"
_DEFAULT_OUTPUT_ROOT = _DEFAULT_DATASETS_ROOT / "graph_r1"
_DEFAULT_BATCH_SIZE = 512

_LEGACY_ALIASES = {
    "graph_r1_hotpotqa": "hotpotqa",
    "graph_r1_2wikimultihopqa": "2wikimultihopqa",
    "graph_r1_musique": "musique",
    "graph_r1_nq": "nq",
    "graph_r1_popqa": "popqa",
    "graph_r1_triviaqa": "triviaqa",
    "graph_r1_hotpotqa_musique": "hotpotqa_musique",
    "graph_r1_nq_hotpotqa": "nq_hotpotqa",
}


def _canonicalize(dataset: str) -> str:
    name = dataset.strip()
    return _LEGACY_ALIASES.get(name, name)


def _resolve_corpus_path(dataset: str, datasets_root: Path) -> Path:
    short = _canonicalize(dataset)
    candidates = (
        datasets_root / "graph_r1" / short / "corpus.json",
        datasets_root / "graph_r1" / f"graph_r1_{short}" / "corpus.json",
        datasets_root / short / "corpus.json",
        datasets_root / f"graph_r1_{short}" / "corpus.json",
        datasets_root / f"{short}_corpus.json",
        datasets_root / dataset / "corpus.json",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Corpus not found for dataset {dataset!r}. Tried: "
        + ", ".join(str(c) for c in candidates)
    )


def write_passage_index(
    parquet_path: Path | str,
    passages: list[str],
    embedding_model: object,
    *,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    namespace: str = "passage",
    chunk_size: int = 5000,
) -> None:
    """Encode passages and write/merge ``passage_embedding.parquet``."""
    import numpy as np
    import pandas as pd

    from src.common.hash_utils import compute_mdhash_id

    path = Path(parquet_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    hash_ids: list[str] = []
    texts: list[str] = []
    embeddings: list[np.ndarray] = []
    if path.is_file():
        df = pd.read_parquet(path)
        hash_ids = df["hash_id"].astype(str).tolist()
        texts = df["text"].astype(str).tolist()
        emb_col = df["embedding"].tolist()
        embeddings = [np.asarray(row, dtype=np.float32).reshape(-1) for row in emb_col]

    existing = set(hash_ids)
    nodes: dict[str, str] = {}
    for text in passages:
        body = str(text)
        hid = compute_mdhash_id(body, prefix=f"{namespace}-")
        if hid not in existing:
            nodes[hid] = body
    if not nodes:
        return

    missing_ids = list(nodes.keys())
    missing_texts = [nodes[h] for h in missing_ids]
    batch_size = max(1, int(batch_size))
    chunk_size = max(1, int(chunk_size))
    total = len(missing_texts)

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        chunk_ids = missing_ids[start:end]
        chunk_texts = missing_texts[start:end]
        chunk_mat = np.asarray(
            embedding_model.encode(
                chunk_texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=batch_size,
            ),
            dtype=np.float32,
        )
        if chunk_mat.ndim == 1:
            chunk_mat = chunk_mat.reshape(1, -1)
        hash_ids.extend(chunk_ids)
        texts.extend(chunk_texts)
        embeddings.extend([np.asarray(row, dtype=np.float32).reshape(-1) for row in chunk_mat])
        print(f"[build_passage_index] embedded {end}/{total} texts", flush=True)

    pd.DataFrame(
        {"hash_id": hash_ids, "text": texts, "embedding": embeddings},
    ).to_parquet(path, index=False)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build passage_embedding.parquet offline.")
    parser.add_argument(
        "--dataset",
        required=True,
        help="Short corpus / bundle name (e.g. hotpotqa). Legacy graph_r1_* OK.",
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=None,
        help="Datasets root (default: <repo>/datasets).",
    )
    parser.add_argument(
        "--output",
        default="",
        help=(
            "Parquet path. Default: "
            "datasets/graph_r1/<dataset>/passage_embedding.parquet."
        ),
    )
    parser.add_argument(
        "--embedding-model",
        default="",
        help="Model path or HF id (default: EMBEDDING_MODEL env).",
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=int(os.environ.get("SANDGRAPH_CHUNK_TOKENS", "400")),
        help="Tiktoken window size (default 400). Ignored with --skip-chunking.",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=int(os.environ.get("SANDGRAPH_CHUNK_OVERLAP_TOKENS", "64")),
        help="Tiktoken overlap (default 64). Ignored with --skip-chunking.",
    )
    parser.add_argument(
        "--skip-chunking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Index corpus texts as-is (default). Graph-R1 rows are already retrieval "
            "units. Pass --no-skip-chunking to sentence-pack long docs here."
        ),
    )
    parser.add_argument(
        "--embed-truncate-tokens",
        type=int,
        default=None,
        metavar="N",
        help=(
            "If set, truncate each passage to N BGE tokens before the vLLM embed "
            "call (FlagEmbedding parity). Full text is still stored in parquet. "
            "Default: no truncation (over-limit inputs raise like plain vLLM)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=_DEFAULT_BATCH_SIZE,
        help=f"Embedding encode batch size (default: {_DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even when parquet already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    from src.data.chunking import chunk_corpus
    from src.common.embedding_client import create_embedding_client, default_embedding_model
    from src.common.env import require_embedding_base_url
    from src.data.qa_bench import load_corpus_docs

    dataset = _canonicalize(args.dataset)
    datasets_root = (args.datasets_root or _DEFAULT_DATASETS_ROOT).resolve()
    model = (args.embedding_model or default_embedding_model()).strip()

    if args.output.strip():
        parquet_path = Path(args.output.strip()).expanduser()
        if not parquet_path.is_absolute():
            parquet_path = (Path.cwd() / parquet_path).resolve()
        else:
            parquet_path = parquet_path.resolve()
    else:
        parquet_path = (_DEFAULT_OUTPUT_ROOT / dataset / "passage_embedding.parquet").resolve()

    if parquet_path.is_file() and not args.force:
        print(f"[build_passage_index] exists, skip: {parquet_path}", flush=True)
        return

    corpus_path = _resolve_corpus_path(dataset, datasets_root)
    docs = load_corpus_docs(corpus_path)
    if args.skip_chunking:
        passages = [d for d in docs if d.strip()]
        chunk_desc = "skip-chunking"
    else:
        passages = chunk_corpus(
            docs,
            chunk_tokens=args.chunk_tokens,
            overlap_tokens=args.overlap_tokens,
        )
        chunk_desc = f"sentence-pack max_tokens={args.chunk_tokens}"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    truncate_n = args.embed_truncate_tokens
    if truncate_n is not None and truncate_n < 1:
        raise SystemExit("--embed-truncate-tokens must be >= 1 when set")
    truncate_desc = (
        f"embed_truncate_tokens={truncate_n}"
        if truncate_n is not None
        else "embed_truncate=off"
    )
    print(
        f"[build_passage_index] dataset={dataset!r} docs={len(docs)} passages={len(passages)} "
        f"{chunk_desc} {truncate_desc} model={model!r} embed={require_embedding_base_url()}",
        flush=True,
    )

    client = create_embedding_client(
        model=model,
        base_url=require_embedding_base_url(),
    )
    if truncate_n is not None:
        from src.common.embed_truncate import GraphR1EmbeddingAdapter

        client = GraphR1EmbeddingAdapter(
            client,
            model_name=model,
            max_length=truncate_n,
        )
    write_passage_index(
        parquet_path,
        passages,
        client,
        batch_size=max(1, int(args.batch_size)),
        namespace="passage",
    )

    if not parquet_path.is_file():
        raise RuntimeError(f"Index build finished but parquet missing: {parquet_path}")
    print(f"[build_passage_index] wrote {parquet_path}", flush=True)


if __name__ == "__main__":
    main()

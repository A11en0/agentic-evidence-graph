#!/usr/bin/env python3
"""Export Graph-R1 QA JSON bundles to verl RL parquet (train + val + test).

Reads prepared bundles::

  datasets/graph_r1/<name>/{train,dev,test}.json

Writes (co-located by default)::

  datasets/graph_r1/<name>/{train,val,test}.parquet
  datasets/graph_r1/<name>/split_manifest.json

Train / val conversion matches the historical Graph-R1 parquet export:

- full ``train.json`` → ``train.parquet`` (``extra_info.split=train``)
- full ``dev.json`` → ``val.parquet`` (no holdout sampling from train)
- ``val_max <= 0`` keeps the entire dev set (default); positive caps with seed 42

Test uses the same row schema; additionally always stores ``extra_info.evidence``
(list, possibly empty) and optional ``evidence_joined``.

Short names (no ``graph_r1_`` prefix). Legacy ``graph_r1_*`` CLI aliases still resolve.

Example::

  python -m src.data.export_graph_r1_parquet --dataset hotpotqa
  python -m src.data.export_graph_r1_parquet --all
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATASETS_ROOT = _REPO_ROOT / "datasets"
_DEFAULT_OUTPUT_ROOT = _DEFAULT_DATASETS_ROOT / "graph_r1"

SUPPORTED_DATASETS = (
    "hotpotqa",
    "2wikimultihopqa",
    "musique",
    "nq",
    "popqa",
    "triviaqa",
    "hotpotqa_musique",
    "nq_hotpotqa",
)

# Old CLI / on-disk names → short canonical names.
_LEGACY_ALIASES: dict[str, str] = {
    "graph_r1_hotpotqa": "hotpotqa",
    "graph_r1_2wikimultihopqa": "2wikimultihopqa",
    "graph_r1_musique": "musique",
    "graph_r1_nq": "nq",
    "graph_r1_popqa": "popqa",
    "graph_r1_triviaqa": "triviaqa",
    "graph_r1_hotpotqa_musique": "hotpotqa_musique",
    "graph_r1_nq_hotpotqa": "nq_hotpotqa",
}

DEFAULT_SEED = 42
# 0 = keep full dev.json (Graph-R1 singles are 128; mix is 256).
DEFAULT_VAL_MAX = 0


def _ensure_repo() -> Path:
    root = _REPO_ROOT
    env = __import__("os").environ.get("SANDGRAPH_REPO_ROOT", "").strip()
    if env:
        root = Path(env).expanduser().resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def canonicalize_dataset(dataset: str) -> str:
    name = dataset.strip()
    return _LEGACY_ALIASES.get(name, name)


def resolve_bundle_dir(dataset: str, datasets_root: Path) -> Path:
    """Locate a Graph-R1 JSON bundle under ``datasets/graph_r1/`` (or legacy paths)."""
    short = canonicalize_dataset(dataset)
    candidates = (
        datasets_root / "graph_r1" / short,
        datasets_root / "graph_r1" / f"graph_r1_{short}",
        datasets_root / short,
        datasets_root / f"graph_r1_{short}",
    )
    for path in candidates:
        if (path / "train.json").is_file():
            return path
    raise FileNotFoundError(
        f"Missing train.json for {dataset!r} (canonical={short!r}). Tried: "
        + ", ".join(str(c / "train.json") for c in candidates)
        + ". Run: python -m src.data.prepare_graph_r1 ..."
    )


def _tag_split(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        record = dict(row)
        extra = dict(record["extra_info"])
        extra["split"] = split
        record["extra_info"] = extra
        out.append(record)
    return out


def _normalize_row_dataset_tag(raw_tag: Any, fallback: str) -> str:
    if isinstance(raw_tag, str) and raw_tag.strip():
        return canonicalize_dataset(raw_tag.strip())
    return canonicalize_dataset(fallback)


def _load_rows_from_json(
    qa_path: Path,
    *,
    dataset: str,
    corpus_dataset: str,
    always_evidence: bool = False,
) -> list[dict[str, Any]]:
    """Build verl parquet rows.

    Train/val must keep ``always_evidence=False`` so empty evidence is omitted
    (same as the previous Graph-R1 export). Test may set ``always_evidence=True``.
    """
    from src.data.qa_bench import eval_row_from_raw, read_json_records

    rows: list[dict[str, Any]] = []
    for raw in read_json_records(qa_path):
        row_dataset = _normalize_row_dataset_tag(raw.get("dataset"), dataset)
        try:
            row = dict(eval_row_from_raw(raw, row_dataset))
        except ValueError:
            # Prepared Graph-R1 rows always carry golden_answers; fall back if
            # DatasetId routing is ambiguous on mixed legacy tags.
            answers = raw.get("golden_answers")
            if isinstance(answers, list) and answers:
                gold_fb: str | list[str] = (
                    [str(x) for x in answers if str(x).strip()]
                    if len(answers) > 1
                    else str(answers[0])
                )
            else:
                gold_fb = str(raw.get("answer") or "")
            row = {
                "question": raw["question"],
                "ground_truth": gold_fb,
                "evidence": list(raw.get("evidence") or []),
            }
            if raw.get("id"):
                row["id"] = str(raw["id"])
        question = str(row["question"])
        gold_raw = row["ground_truth"]
        if isinstance(gold_raw, list):
            gold = [str(x) for x in gold_raw if str(x).strip()]
        else:
            gold = [str(gold_raw)] if str(gold_raw).strip() else []
        if not gold:
            raise ValueError(f"empty ground_truth for question={question!r}")
        data_source = f"sandgraph/{row_dataset}"
        record: dict[str, Any] = {
            "data_source": data_source,
            "prompt": [{"role": "user", "content": question}],
            "ability": "qa",
            "reward_model": {"style": "rule", "ground_truth": gold},
            "extra_info": {
                "question": question,
                "dataset": str(row_dataset),
                "corpus_dataset": corpus_dataset,
                "index": len(rows),
            },
        }
        if row.get("id"):
            record["extra_info"]["question_id"] = row["id"]
        evidence = row.get("evidence")
        if evidence:
            record["extra_info"]["evidence"] = list(evidence)
        elif always_evidence:
            record["extra_info"]["evidence"] = []
        if always_evidence and "evidence_joined" in raw:
            record["extra_info"]["evidence_joined"] = bool(raw.get("evidence_joined"))
        rows.append(record)
    return rows


def export_graph_r1_parquet(
    dataset: str,
    *,
    datasets_root: Path,
    output_dir: Path,
    val_max: int = DEFAULT_VAL_MAX,
    seed: int = DEFAULT_SEED,
    max_train_samples: int | None = None,
    corpus_dataset: str | None = None,
    write_test: bool = True,
) -> dict[str, int]:
    short = canonicalize_dataset(dataset)
    if short not in SUPPORTED_DATASETS:
        raise ValueError(
            f"unsupported dataset {dataset!r} (canonical={short!r}); "
            f"choose from {SUPPORTED_DATASETS} (or legacy graph_r1_* aliases)"
        )

    bundle = resolve_bundle_dir(short, datasets_root)
    corpus = canonicalize_dataset((corpus_dataset or short).strip() or short)
    train_json = bundle / "train.json"
    dev_json = bundle / "dev.json"
    test_json = bundle / "test.json"
    if not dev_json.is_file():
        raise FileNotFoundError(f"Missing {dev_json} (Graph-R1 val = official qa_dev)")

    train_loaded = _load_rows_from_json(train_json, dataset=short, corpus_dataset=corpus)
    n_train_source = len(train_loaded)
    train_rows = _tag_split(train_loaded, "train")
    val_rows = _tag_split(
        _load_rows_from_json(dev_json, dataset=short, corpus_dataset=corpus),
        "val",
    )
    if val_max > 0 and len(val_rows) > val_max:
        rng = random.Random(seed)
        val_rows = rng.sample(val_rows, val_max)

    if max_train_samples is not None and max_train_samples > 0:
        train_rows = train_rows[:max_train_samples]

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(train_rows).to_parquet(output_dir / "train.parquet", index=False)
    pd.DataFrame(val_rows).to_parquet(output_dir / "val.parquet", index=False)

    n_test = 0
    source_test: str | None = None
    if write_test:
        if not test_json.is_file():
            raise FileNotFoundError(f"Missing {test_json}")
        test_rows = _tag_split(
            _load_rows_from_json(
                test_json,
                dataset=short,
                corpus_dataset=corpus,
                always_evidence=True,
            ),
            "test",
        )
        pd.DataFrame(test_rows).to_parquet(output_dir / "test.parquet", index=False)
        n_test = len(test_rows)
        source_test = str(test_json.resolve())

    manifest = {
        "dataset": short,
        "bundle_dir": str(bundle.resolve()),
        "source_train_json": str(train_json.resolve()),
        "source_val_json": str(dev_json.resolve()),
        "source_test_json": source_test,
        "val_from": "json",
        "output_dir": str(output_dir.resolve()),
        "n_source": n_train_source,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": n_test,
        "val_max": val_max,
        "seed": seed,
        "max_train_samples": max_train_samples,
        "train_val_overlap": False,
        "exporter": "src.data.export_graph_r1_parquet",
    }
    # Merge: keep prepare/mix corpus fields; export fields above take precedence on clash.
    _PRESERVE = (
        "bundle",
        "release_name",
        "release_dir",
        "max_content_tokens",
        "chunk_token_size",
        "chunk_overlap_token_size",
        "n_context_unique",
        "n_unique_overlong_split",
        "corpus_source",
        "corpus_titles",
        "n_corpus_chunks",
        "n_train",
        "n_dev",
        "n_test",
        "sources",
        "train_by_dataset",
        "dev_by_dataset",
        "test_by_dataset",
        "corpus_by_dataset",
        "index_concat",
        "index_hint",
        "eval_note",
        "metric_note",
        "golden_answers",
        "evidence_join",
    )
    existing_path = output_dir / "split_manifest.json"
    if existing_path.is_file():
        try:
            old = json.loads(existing_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            old = None
        if isinstance(old, dict):
            preserved = {k: old[k] for k in _PRESERVE if k in old}
            # Migrate legacy prepare keys.
            if "release_name" not in preserved and "graph_r1_source" in old:
                preserved["release_name"] = old["graph_r1_source"]
            if "release_dir" not in preserved and "graph_r1_dir" in old:
                preserved["release_dir"] = old["graph_r1_dir"]
            manifest = {**preserved, **manifest}
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return {"n_train": len(train_rows), "n_val": len(val_rows), "n_test": n_test}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    choices = list(SUPPORTED_DATASETS) + list(_LEGACY_ALIASES)
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        choices=choices,
        help="Short bundle name (e.g. hotpotqa); legacy graph_r1_* aliases OK.",
    )
    parser.add_argument("--all", action="store_true", help="Export every supported bundle.")
    parser.add_argument("--datasets-root", type=Path, default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Parent for <dataset>/{{train,val,test}}.parquet (default: datasets/graph_r1).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Exact output dir (only valid with a single --dataset).",
    )
    parser.add_argument(
        "--val-max",
        type=int,
        default=DEFAULT_VAL_MAX,
        help="Cap val size; <=0 keeps full dev.json (default: 0).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional cap on train rows (smoke tests). Val/test unchanged.",
    )
    parser.add_argument("--corpus-dataset", default=None)
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Only write train.parquet + val.parquet (legacy two-file layout).",
    )
    args = parser.parse_args(argv)

    if args.all:
        names = list(SUPPORTED_DATASETS)
    elif args.datasets:
        names = [canonicalize_dataset(n) for n in dict.fromkeys(args.datasets)]
    else:
        parser.error("pass --dataset NAME and/or --all")

    if args.output_dir is not None and len(names) != 1:
        parser.error("--output-dir requires exactly one --dataset")

    _ensure_repo()
    datasets_root = (args.datasets_root or _DEFAULT_DATASETS_ROOT).resolve()
    output_root = (args.output_root or _DEFAULT_OUTPUT_ROOT).resolve()

    for name in names:
        out = args.output_dir.resolve() if args.output_dir is not None else (output_root / name)
        counts = export_graph_r1_parquet(
            name,
            datasets_root=datasets_root,
            output_dir=out,
            val_max=args.val_max,
            seed=args.seed,
            max_train_samples=args.max_train_samples,
            corpus_dataset=args.corpus_dataset,
            write_test=not args.skip_test,
        )
        extra = ""
        if counts["n_train"] >= 64:
            extra = f" (≈{(counts['n_train'] // 64) * 2} steps @ bs=64 × 2 epochs)"
        print(
            f"[{name}] Wrote {counts['n_train']} train + {counts['n_val']} val"
            + (f" + {counts['n_test']} test" if not args.skip_test else "")
            + f" → {out}{extra}",
            flush=True,
        )


if __name__ == "__main__":
    main()

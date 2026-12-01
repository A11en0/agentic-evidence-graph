#!/usr/bin/env python3
"""Normalize verl val_only jsonl dump → ``predictions.json`` (predictions schema).

Example::

  python -m src.eval.normalize_val_dump \\
    --raw-dir results/.../raw \\
    --val-parquet datasets/graph_r1/musique/test.parquet \\
    --output-dir results/.../musique/search_r1/r24_step_200
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.eval.predictions import normalize_val_dump


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Dir with verl *.jsonl dump")
    parser.add_argument(
        "--val-parquet",
        type=Path,
        required=True,
        help="Same parquet passed as data.val_files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Run dir; writes predictions.json + run_manifest.json",
    )
    args = parser.parse_args(argv)

    out = normalize_val_dump(
        raw_dir=args.raw_dir.resolve(),
        val_parquet=args.val_parquet.resolve(),
        output_dir=args.output_dir.resolve(),
    )
    print(f"[normalize_val_dump] wrote {out}", flush=True)


if __name__ == "__main__":
    main()

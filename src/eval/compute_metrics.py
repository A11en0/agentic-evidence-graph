#!/usr/bin/env python3
"""Offline metrics from ``predictions.json``.

Writes ``metrics.json`` (EM/F1/retrieval). When SandGraph agent trajectories are
present, also writes ``metrics_sandgraph_extra.json``.

Example::

  python -m src.eval.compute_metrics --run-dir results/.../musique/search_r1/r24_step_200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.eval.metrics import aggregate_eval_metrics, compute_per_sample_metrics
from src.eval.metrics.agent_behavior_metrics import (
    aggregate_sandgraph_agent_behavior,
    augment_sandgraph_pipeline_trajectory_evidence_hits,
)
from src.eval.passages import assign_retrieved_passages
from src.eval.predictions import load_predictions_json, write_predictions_json


def _maybe_write_sandgraph_extra(
    run_dir: Path,
    predictions: list[dict[str, Any]],
) -> Path | None:
    has_traj = any(
        isinstance(row.get("sandgraph_pipeline_agent_trajectory"), list)
        and row.get("sandgraph_pipeline_agent_trajectory")
        for row in predictions
    )
    if not has_traj:
        return None
    for row in predictions:
        evidence = [str(x) for x in (row.get("evidence") or []) if str(x).strip()]
        augment_sandgraph_pipeline_trajectory_evidence_hits(row, evidence)
    extra = aggregate_sandgraph_agent_behavior(predictions)
    extra["n"] = len(predictions)
    out = run_dir / "metrics_sandgraph_extra.json"
    out.write_text(json.dumps(extra, indent=2) + "\n", encoding="utf-8")
    print(f"[compute_metrics] sandgraph_extra n={extra['n']} → {out}", flush=True)
    return out


def compute_run_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    for row in predictions:
        assign_retrieved_passages(row)
    preds = [str(r.get("pred_answer") or "") for r in predictions]
    golds = [r.get("gold_answer") for r in predictions]
    questions = [str(r.get("question") or "") for r in predictions]
    bags = [list(r.get("retrieved_passages") or []) for r in predictions]
    has_passages = any(bags)
    contexts = bags if has_passages else None
    evidence = None
    if has_passages:
        evidence = [
            [str(x) for x in (r.get("evidence") or []) if str(x).strip()]
            for r in predictions
        ]
    per_sample = compute_per_sample_metrics(
        preds,
        golds,
        use_llm_metrics=False,
        execution_times=None,
        questions=questions,
        contexts=contexts,
        evidence=evidence,
        eval_llm=None,
        show_progress=False,
    )
    metrics = aggregate_eval_metrics(per_sample, execution_times=None)
    metrics["n"] = len(predictions)
    return metrics


def write_run_metrics(
    run_dir: Path,
    predictions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write ``metrics.json`` from in-memory rows or ``run_dir/predictions.json``."""
    run_dir = run_dir.resolve()
    pred_path = run_dir / "predictions.json"
    if predictions is None:
        if not pred_path.is_file():
            raise SystemExit(f"missing {pred_path}")
        predictions = load_predictions_json(pred_path)
    missing_bag = any("retrieved_passages" not in row for row in predictions)
    metrics = compute_run_metrics(predictions)
    if missing_bag:
        write_predictions_json(pred_path, predictions)
        print(f"[compute_metrics] backfilled retrieved_passages → {pred_path}", flush=True)
    out = run_dir / "metrics.json"
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"[compute_metrics] n={metrics['n']} em={metrics.get('em')} f1={metrics.get('f1')} → {out}",
        flush=True,
    )
    for key in (
        "retrieval_recall",
        "retrieval_precision",
        "retrieval_f1",
        "p_rr1",
        "asr@rr1",
    ):
        if key in metrics:
            print(f"  {key}={metrics[key]}", flush=True)
    _maybe_write_sandgraph_extra(run_dir, predictions)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directory containing predictions.json",
    )
    args = parser.parse_args(argv)

    write_run_metrics(args.run_dir.resolve())


if __name__ == "__main__":
    main()

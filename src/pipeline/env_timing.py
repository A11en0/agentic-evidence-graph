"""Process-local env phase timing for SandGraph GRPO profiling."""

from __future__ import annotations

import os
import threading
from typing import Any

_lock = threading.Lock()

# EmbedNerBatchExecutor phases (retrieve / NER / encode over HTTP)
PREFETCH_PHASES = (
    "embed_query",
    "retrieval",
    "rebuild_ner",
    "rebuild_encode",
    "question_seed_ner",
    "question_seed_encode",
)

# CPU env worker (LocalGraphEnv apply path)
CPU_ENV_PHASES = (
    "ingest_merge",
    "sync_graph",
    "observation",
    "prune_apply",
)

ALL_ENV_PHASES = PREFETCH_PHASES + CPU_ENV_PHASES

# Display labels (log output)
PHASE_LABELS: dict[str, str] = {
    "embed_query": "prefetch_embed_query",
    "retrieval": "prefetch_retrieval",
    "rebuild_ner": "prefetch_ner",
    "rebuild_encode": "prefetch_encode",
    "question_seed_ner": "prefetch_question_ner",
    "question_seed_encode": "prefetch_question_encode",
    "ingest_merge": "cpu_ingest",
    "sync_graph": "cpu_sync_graph",
    "observation": "cpu_observation",
    "prune_apply": "cpu_prune_apply",
}


def env_timing_enabled() -> bool:
    raw = os.environ.get("SANDGRAPH_ENV_TIMING", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


_stats: dict[str, dict[str, float | int]] = {name: {"count": 0, "total_s": 0.0, "max_s": 0.0} for name in ALL_ENV_PHASES}


def record_env_phase(phase: str, duration_s: float) -> None:
    if not env_timing_enabled():
        return
    if phase not in _stats:
        return
    with _lock:
        bucket = _stats[phase]
        bucket["count"] = int(bucket["count"]) + 1
        bucket["total_s"] = float(bucket["total_s"]) + duration_s
        if duration_s > float(bucket["max_s"]):
            bucket["max_s"] = duration_s


def _bucket_dict(bucket: dict[str, float | int]) -> dict[str, Any]:
    count = int(bucket["count"])
    total_s = float(bucket["total_s"])
    return {
        "count": count,
        "total_s": round(total_s, 4),
        "avg_s": round(total_s / count, 4) if count else 0.0,
        "max_s": round(float(bucket["max_s"]), 4),
    }


def get_env_timing_stats() -> dict[str, Any]:
    with _lock:
        out: dict[str, Any] = {name: _bucket_dict(_stats[name]) for name in ALL_ENV_PHASES}

        prefetch_total = sum(float(out.get(name, {}).get("total_s", 0.0)) for name in PREFETCH_PHASES)
        cpu_total = sum(float(out.get(name, {}).get("total_s", 0.0)) for name in CPU_ENV_PHASES)
        grand_total = prefetch_total + cpu_total
        out["prefetch_total_s"] = round(prefetch_total, 4)
        out["cpu_env_total_s"] = round(cpu_total, 4)
        out["grand_total_s"] = round(grand_total, 4)
        share_names = (*PREFETCH_PHASES, *CPU_ENV_PHASES)
        if grand_total > 0:
            out["share"] = {name: round(float(out.get(name, {}).get("total_s", 0.0)) / grand_total, 4) for name in share_names}
        else:
            out["share"] = {name: 0.0 for name in share_names}
        return out


def reset_env_timing_stats() -> None:
    with _lock:
        for name in ALL_ENV_PHASES:
            _stats[name] = {"count": 0, "total_s": 0.0, "max_s": 0.0}

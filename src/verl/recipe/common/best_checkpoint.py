# Copyright (c) SandGraph contributors.
"""Val-driven best checkpoint tracking (ms-swift save_total_limit=1 style)."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

logger = logging.getLogger(__name__)

BEST_METRIC_FILENAME = "best_metric.json"
BEST_CKPT_LINKNAME = "best"
LATEST_CKPT_LINKNAME = "latest"
DEFAULT_METRIC_SUFFIX = "/em/mean@1"
OVERALL_EM_KEY = "val-core/em/mean@1"


def keeps_latest_with_best(*, best_ckpt_enabled: bool, max_actor_ckpt_to_keep: int | None) -> bool:
    """True when best_ckpt is on and retention allows one extra latest checkpoint."""
    return bool(best_ckpt_enabled) and isinstance(max_actor_ckpt_to_keep, int) and max_actor_ckpt_to_keep > 1


def resolve_best_plus_latest_retention(max_actor_ckpt_to_keep: int | None) -> int | None:
    """Disk slots for best + at most one latest: ``min(max_actor_ckpt_to_keep, 2)``."""
    if not isinstance(max_actor_ckpt_to_keep, int) or max_actor_ckpt_to_keep <= 0:
        return None
    if max_actor_ckpt_to_keep <= 1:
        return 1
    return min(max_actor_ckpt_to_keep, 2)


class _TrainerLike(Protocol):
    global_steps: int
    config: Any

    def _save_checkpoint(self) -> None: ...


@dataclass
class BestCheckpointConfig:
    enabled: bool = False
    metric_keys: list[str] = field(default_factory=list)
    metric_suffix: str = DEFAULT_METRIC_SUFFIX
    metric_prefix: str = "val-core/"
    aggregate: str = "mean"
    greater_is_better: bool = True

    @classmethod
    def from_recipe_config(cls, config: Any, recipe_name: str | None = None) -> BestCheckpointConfig:
        raw = _read_best_ckpt_raw(config, recipe_name)
        keys = raw.get("metric_keys") or []
        return cls(
            enabled=bool(raw.get("enabled", False)),
            metric_keys=[str(k) for k in keys],
            metric_suffix=str(raw.get("metric_suffix", DEFAULT_METRIC_SUFFIX)),
            metric_prefix=str(raw.get("metric_prefix", "val-core/")),
            aggregate=str(raw.get("aggregate", "mean")),
            greater_is_better=bool(raw.get("greater_is_better", True)),
        )


def _read_best_ckpt_raw(config: Any, recipe_name: str | None = None) -> dict[str, Any]:
    """Prefer ``trainer.best_ckpt``; fall back to legacy ``recipe.*.best_ckpt``."""
    try:
        raw = config.trainer.get("best_ckpt")
        if raw is not None:
            return dict(raw)
    except Exception:
        pass

    try:
        recipe = config.recipe
    except Exception:
        return {}

    if recipe_name is not None:
        try:
            return dict(recipe.get(recipe_name, {}).get("best_ckpt") or {})
        except Exception:
            return {}

    # Prefer an enabled block; else first non-empty best_ckpt under recipe.*.
    fallback: dict[str, Any] = {}
    for name in recipe.keys():
        try:
            raw = dict(recipe.get(name, {}).get("best_ckpt") or {})
        except Exception:
            continue
        if not raw:
            continue
        if raw.get("enabled"):
            return raw
        if not fallback:
            fallback = raw
    return fallback


def discover_metric_keys(val_metrics: dict[str, float], cfg: BestCheckpointConfig) -> list[str]:
    if cfg.metric_keys:
        return [k for k in cfg.metric_keys if k in val_metrics]
    # Prefer sample-weighted overall EM over per-dataset keys (averaging
    # overall + splits would double-count).
    if OVERALL_EM_KEY in val_metrics:
        return [OVERALL_EM_KEY]
    suffix = cfg.metric_suffix
    prefix = cfg.metric_prefix
    overall = f"{prefix.rstrip('/')}{suffix if suffix.startswith('/') else '/' + suffix}"
    if overall in val_metrics:
        return [overall]
    return sorted(k for k in val_metrics if k.startswith(prefix) and k.endswith(suffix))


def aggregate_metric_values(values: list[float], mode: str) -> float | None:
    if not values:
        return None
    if mode == "min":
        return min(values)
    if mode == "max":
        return max(values)
    return sum(values) / len(values)


def extract_val_score(val_metrics: dict[str, float], cfg: BestCheckpointConfig) -> tuple[float | None, dict[str, float]]:
    keys = discover_metric_keys(val_metrics, cfg)
    selected = {k: float(val_metrics[k]) for k in keys}
    score = aggregate_metric_values(list(selected.values()), cfg.aggregate)
    return score, selected


def is_improved(score: float, best_score: float | None, *, greater_is_better: bool) -> bool:
    if best_score is None:
        return True
    if greater_is_better:
        return score > best_score
    return score < best_score


def _metric_path(ckpt_dir: str) -> str:
    return os.path.join(ckpt_dir, BEST_METRIC_FILENAME)


def load_best_metric_state(ckpt_dir: str) -> dict[str, Any] | None:
    path = _metric_path(ckpt_dir)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_best_metric_state(ckpt_dir: str, payload: dict[str, Any]) -> None:
    os.makedirs(ckpt_dir, exist_ok=True)
    path = _metric_path(ckpt_dir)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def update_best_symlink(ckpt_dir: str, global_step: int) -> None:
    _update_ckpt_symlink(ckpt_dir, BEST_CKPT_LINKNAME, global_step)


def update_latest_symlink(ckpt_dir: str, global_step: int) -> None:
    _update_ckpt_symlink(ckpt_dir, LATEST_CKPT_LINKNAME, global_step)


def _update_ckpt_symlink(ckpt_dir: str, link_name: str, global_step: int) -> None:
    link_path = os.path.join(ckpt_dir, link_name)
    target_rel = f"global_step_{global_step}"
    if os.path.islink(link_path) or os.path.exists(link_path):
        os.remove(link_path)
    os.symlink(target_rel, link_path)


class BestCheckpointTracker:
    """Val-driven best checkpoint; optional latest slot when max_actor_ckpt_to_keep > 1."""

    def __init__(self, *, ckpt_dir: str, cfg: BestCheckpointConfig) -> None:
        self.ckpt_dir = os.path.abspath(ckpt_dir)
        self.cfg = cfg
        self.best_score: float | None = None
        self.best_step: int | None = None
        self._load_state()

    @classmethod
    def from_trainer_config(
        cls,
        config: Any,
        ckpt_dir: str,
        *,
        recipe_name: str | None = None,
    ) -> BestCheckpointTracker | None:
        """Build tracker when ``trainer.best_ckpt.enabled`` (or legacy recipe path) is on."""
        del recipe_name  # Config is discovered from trainer.best_ckpt / recipe.*.best_ckpt.
        cfg = BestCheckpointConfig.from_recipe_config(config)
        if not cfg.enabled:
            return None
        return cls(ckpt_dir=ckpt_dir, cfg=cfg)

    def _load_state(self) -> None:
        state = load_best_metric_state(self.ckpt_dir)
        if not state:
            return
        score = state.get("score")
        step = state.get("step")
        if isinstance(score, (int, float)):
            self.best_score = float(score)
        if isinstance(step, int):
            self.best_step = step

    def maybe_save(
        self,
        trainer: _TrainerLike,
        val_metrics: dict[str, float],
        *,
        timing_raw: dict | None = None,
    ) -> bool:
        score, selected = extract_val_score(val_metrics, self.cfg)
        if score is None:
            logger.warning(
                "best_ckpt: no matching val metrics (prefix=%s suffix=%s keys=%s); skip save",
                self.cfg.metric_prefix,
                self.cfg.metric_suffix,
                self.cfg.metric_keys,
            )
            return False

        if not is_improved(score, self.best_score, greater_is_better=self.cfg.greater_is_better):
            logger.info(
                "best_ckpt: step=%d score=%.6f not improved vs best=%.6f (step=%s); skip save",
                trainer.global_steps,
                score,
                self.best_score if self.best_score is not None else float("nan"),
                self.best_step,
            )
            return False

        prev = (self.best_score, self.best_step)
        new_step = int(trainer.global_steps)
        self.best_score = score
        self.best_step = new_step
        try:
            trainer._save_checkpoint()
        except Exception:
            self.best_score, self.best_step = prev
            raise
        payload = {
            "step": self.best_step,
            "score": score,
            "metrics": selected,
            "aggregate": self.cfg.aggregate,
            "greater_is_better": self.cfg.greater_is_better,
            "previous_best_score": prev[0],
            "previous_best_step": prev[1],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        write_best_metric_state(self.ckpt_dir, payload)
        try:
            update_best_symlink(self.ckpt_dir, self.best_step)
        except OSError as exc:
            logger.warning("best_ckpt: failed to update %s symlink: %s", BEST_CKPT_LINKNAME, exc)

        logger.info(
            "best_ckpt: saved global_step_%d score=%.6f metrics=%s (prev best=%s @ step=%s)",
            self.best_step,
            score,
            selected,
            prev[0],
            prev[1],
        )
        del timing_raw
        return True

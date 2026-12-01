# Copyright (c) SandGraph contributors.
"""Resolve recipe rollout modules from Hydra config (no VERL_ROLLOUT_RECIPE).

Package is inferred from ``actor_rollout_ref.rollout.agent.agent_loop_manager_class``
(e.g. ``recipe.sandgraph.agent_loop_manager.X`` → ``recipe.sandgraph``),
falling back to the first key under ``config.recipe``.
"""

from __future__ import annotations

import importlib
from typing import Any


def resolve_rollout_package(config: Any) -> str:
    """Return ``recipe.<name>`` for the active rollout implementation."""
    fqn = ""
    try:
        agent = config.actor_rollout_ref.rollout.get("agent") or {}
        fqn = str(agent.get("agent_loop_manager_class") or "").strip()
    except Exception:
        fqn = ""

    parts = fqn.split(".")
    if len(parts) >= 2 and parts[0] == "recipe":
        return f"{parts[0]}.{parts[1]}"

    try:
        names = list(config.recipe.keys())
    except Exception:
        names = []
    if names:
        return f"recipe.{names[0]}"

    raise ValueError(
        "Cannot resolve rollout package: set "
        "actor_rollout_ref.rollout.agent.agent_loop_manager_class "
        "(e.g. recipe.sandgraph.agent_loop_manager....) or config.recipe.*"
    )


def rollout_persistence(config: Any):
    return importlib.import_module(f"{resolve_rollout_package(config)}.rollout_persistence")


def rollout_metrics(config: Any):
    return importlib.import_module(f"{resolve_rollout_package(config)}.rollout_metrics")

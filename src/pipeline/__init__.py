# Copyright (c) SandGraph contributors.
"""SandGraph pipeline package (lazy exports — avoid pulling heavy deps on config-only imports)."""

from __future__ import annotations

__all__ = [
    "LocalGraphEnv",
    "SandgraphConfig",
    "SandgraphPipelineConfig",
]


def __getattr__(name: str):
    if name in ("SandgraphConfig", "SandgraphPipelineConfig"):
        from recipe.sandgraph.config import SandgraphConfig, SandgraphPipelineConfig

        return SandgraphConfig if name == "SandgraphConfig" else SandgraphPipelineConfig
    if name == "LocalGraphEnv":
        from src.pipeline.graph_env import LocalGraphEnv

        return LocalGraphEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

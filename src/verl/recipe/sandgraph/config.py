# Copyright (c) SandGraph contributors.
"""Unified SandGraph config: dataclass + Hydra resolve / apply.

Call ``apply_sandgraph_recipe(config)`` on every process that needs knobs
(driver, rollout manager, RewardLoopWorker).

Entry points:
  - ``SandgraphConfig`` — single dataclass (pipeline + GRPO knobs)
  - ``resolve_sandgraph_config`` — defaults ← Hydra ← overrides
  - ``get_sandgraph_config`` — last applied config (or defaults)
  - ``apply_sandgraph_recipe`` — resolve + store active config; push
    outcome_reward module attrs (ANSWER_METRIC, …). Step / GiGPO knobs
    are read via ``get_sandgraph_config()`` (no module globals).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any


@dataclass
class SandgraphConfig:
    """Single config for env / retrieval / graph / observation / GRPO knobs."""

    # --- pipeline / retrieval / graph / observation ---
    retrieve_topk: int = 5
    enable_retrieve_exclude_hashes: bool = True
    retrieve_anchor_boost: float = 0.05
    ppr_question_seed_alpha: float = 0.6
    prioritize_frontier_anchors: bool = True
    include_reasoning_note_in_history: bool = True
    max_reasoning_note_chars: int = 160
    enable_combined_prune_expand: bool = True
    passive_prune_bridge_protection: bool = True
    embedding_batch_size: int = 512
    spacy_ner_pipe_batch_size: int = 512

    # Rollout limits (filled from Hydra data.* / rollout.multi_turn in manager.create).
    max_turns: int = 4
    max_prompt_length: int = 0
    max_response_length: int = 0
    apply_chat_template_kwargs: dict[str, Any] = field(default_factory=dict)

    obs_prune_bottom_k: int = 3
    obs_expand_anchor_top_k: int = 3
    obs_anchor_entities_top_k: int = 3
    anchor_entities_top_k: int = 30

    max_iterations: int = 3
    top_k_sentence: int = 1
    iteration_threshold: float = 0.5
    passage_ratio: float = 1.5
    passage_node_weight: float = 0.10
    damping: float = 0.7
    enable_hybrid_attribute_fallback: bool = False
    attribute_keyword_boost: float = 0.25
    attribute_query_keywords: list[str] = field(
        default_factory=lambda: [
            "born",
            "birth",
            "where",
            "when",
            "located",
            "location",
            "founded",
            "founder",
            "died",
            "death",
            "nationality",
            "capital",
            "date",
            "year",
        ]
    )

    embedding_model: Any = field(default=None, repr=False)

    # --- recipe.sandgraph training knobs (reward / GPGPO) ---
    outcome_reward: str = "em"  # em | f1
    answer_metric: str = "em"  # em | token-f1 (synced from outcome_reward)
    answer_reward_coef: float = 1.0
    f1_shaping_coef: float = 0.0
    format_reward_coef: float = 0.1
    refine_reward_coef: float = 0.1
    prune_tool_bonus: float = 0.1
    early_stop_prune_parity: bool = True
    verify_tool_bonus: float = 0.0
    invalid_action_penalty_coef: float = 0.01
    turn_penalty: float = 0.0
    gigpo_gamma: float = 0.95
    step_process_lambda: float = 0.5
    step_advantage_scope: str = "info"
    phi_alpha: float = 1.0
    phi_sim: str = "embed"
    phi_tau: float = 0.4
    phi_hinge: bool = True
    phi_mean_pool: bool = True
    phi_outcome_gate: bool = True
    ppr_k: int = 3
    # --- IGPO-style step-level potential / information gain knobs ---
    step_reward_mode: str = "incremental_phi"  # incremental_phi | gt_potential_ig | logprob_ig
    igpo_norm_first: bool = False
    ig_gt_beta: float = 1.0
    ig_anchor_beta: float = 0.5
    ig_bloat_penalty: float = 0.015
    ig_noop_penalty: float = 0.05
    ig_failed_pos_gate: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_updates(self, **kwargs: Any) -> SandgraphConfig:
        return replace(self, **kwargs)


# Backward-compatible alias.
SandgraphPipelineConfig = SandgraphConfig

_FIELD_NAMES = {f.name for f in fields(SandgraphConfig)}
_ACTIVE_CONFIG: SandgraphConfig | None = None


def sandgraph_config_from_mapping(raw: dict[str, Any] | None = None) -> SandgraphConfig:
    """Build ``SandgraphConfig`` from a plain mapping (unknown keys ignored)."""
    raw = dict(raw or {})
    kwargs = {k: v for k, v in raw.items() if k in _FIELD_NAMES and v is not None}
    return SandgraphConfig(**kwargs)


def _to_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _hydra_recipe_mapping(config: Any | None) -> dict[str, Any]:
    if config is None:
        return {}
    try:
        from omegaconf import OmegaConf

        raw = OmegaConf.select(config, "recipe.sandgraph")
        if raw is not None:
            as_dict = OmegaConf.to_container(raw, resolve=True)
            if isinstance(as_dict, dict):
                return dict(as_dict)
    except Exception:
        pass
    if isinstance(config, dict):
        recipe = (config.get("recipe") or {}).get("sandgraph")
    else:
        recipe = getattr(getattr(config, "recipe", None), "sandgraph", None)
    if isinstance(recipe, dict):
        return dict(recipe)
    if recipe is not None and hasattr(recipe, "items"):
        return {str(k): v for k, v in recipe.items()}
    return {}


def _coerce_config(cfg: SandgraphConfig) -> SandgraphConfig:
    """Coerce types / defaults. String enums are used as-is (``em``|``f1``, etc.)."""
    outcome = cfg.outcome_reward or "em"
    # Keep answer_metric in reward.py vocabulary (em | token-f1).
    answer_metric = "token-f1" if outcome == "f1" else "em"
    return cfg.with_updates(
        outcome_reward=outcome,
        answer_metric=answer_metric,
        phi_hinge=_to_bool(cfg.phi_hinge, True),
        enable_retrieve_exclude_hashes=_to_bool(cfg.enable_retrieve_exclude_hashes, True),
        retrieve_anchor_boost=max(0.0, float(cfg.retrieve_anchor_boost)),
        ppr_question_seed_alpha=min(1.0, max(0.0, float(cfg.ppr_question_seed_alpha))),
        prioritize_frontier_anchors=_to_bool(cfg.prioritize_frontier_anchors, True),
        include_reasoning_note_in_history=_to_bool(cfg.include_reasoning_note_in_history, True),
        max_reasoning_note_chars=max(0, int(cfg.max_reasoning_note_chars)),
        enable_combined_prune_expand=_to_bool(cfg.enable_combined_prune_expand, True),
        passive_prune_bridge_protection=_to_bool(cfg.passive_prune_bridge_protection, True),
        phi_sim=cfg.phi_sim or "embed",
        step_advantage_scope=cfg.step_advantage_scope or "info",
        ppr_k=max(1, int(cfg.ppr_k or 3)),
        retrieve_topk=max(1, int(cfg.retrieve_topk or 5)),
        answer_reward_coef=float(cfg.answer_reward_coef or 0.0),
        turn_penalty=float(cfg.turn_penalty or 0.0),
        f1_shaping_coef=max(0.0, float(cfg.f1_shaping_coef or 0.0)),
        format_reward_coef=float(cfg.format_reward_coef or 0.0),
        refine_reward_coef=float(cfg.refine_reward_coef or 0.0),
        prune_tool_bonus=float(cfg.prune_tool_bonus or 0.0),
        early_stop_prune_parity=_to_bool(cfg.early_stop_prune_parity, True),
        verify_tool_bonus=float(cfg.verify_tool_bonus or 0.0),
        invalid_action_penalty_coef=float(cfg.invalid_action_penalty_coef or 0.0),
        gigpo_gamma=float(cfg.gigpo_gamma or 0.0),
        step_process_lambda=float(cfg.step_process_lambda or 0.0),
        phi_alpha=float(cfg.phi_alpha or 0.0),
        phi_tau=float(cfg.phi_tau or 0.0),
        phi_mean_pool=_to_bool(cfg.phi_mean_pool, True),
        phi_outcome_gate=_to_bool(cfg.phi_outcome_gate, True),
        step_reward_mode=str(cfg.step_reward_mode or "incremental_phi").strip().lower(),
        igpo_norm_first=_to_bool(cfg.igpo_norm_first, False),
        ig_gt_beta=float(cfg.ig_gt_beta if cfg.ig_gt_beta is not None else 1.0),
        ig_anchor_beta=float(cfg.ig_anchor_beta if cfg.ig_anchor_beta is not None else 0.5),
        ig_bloat_penalty=max(0.0, float(cfg.ig_bloat_penalty if cfg.ig_bloat_penalty is not None else 0.015)),
        ig_noop_penalty=max(0.0, float(cfg.ig_noop_penalty if cfg.ig_noop_penalty is not None else 0.05)),
        ig_failed_pos_gate=max(0.0, float(cfg.ig_failed_pos_gate if cfg.ig_failed_pos_gate is not None else 0.5)),
    )


def resolve_sandgraph_config(
    config: Any | None = None,
    overrides: dict[str, Any] | None = None,
) -> SandgraphConfig:
    """Merge dataclass defaults ← ``recipe.sandgraph`` ← overrides."""
    merged: dict[str, Any] = {}
    merged.update(_hydra_recipe_mapping(config))
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                merged[str(key)] = value
    return _coerce_config(sandgraph_config_from_mapping(merged))


def resolve_sandgraph_recipe(
    config: Any | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Backward-compatible dict view of ``resolve_sandgraph_config``."""
    cfg = resolve_sandgraph_config(config, overrides)
    return cfg.to_dict()


def get_sandgraph_config() -> SandgraphConfig:
    """Last config from ``apply_sandgraph_recipe``, else defaults."""
    return _ACTIVE_CONFIG if _ACTIVE_CONFIG is not None else SandgraphConfig()


_REWARD_MODULE_REGISTRY: list[Any] = []


def register_reward_module(mod: Any) -> None:
    if mod is None or not hasattr(mod, "ANSWER_METRIC"):
        return
    if mod not in _REWARD_MODULE_REGISTRY:
        _REWARD_MODULE_REGISTRY.append(mod)


def _iter_sandgraph_reward_modules():
    import sys

    import recipe.sandgraph.outcome_reward as outcome_reward

    seen: set[int] = set()
    for mod in (outcome_reward, *_REWARD_MODULE_REGISTRY):
        if mod is None or id(mod) in seen:
            continue
        seen.add(id(mod))
        yield mod
    for mod in list(sys.modules.values()):
        if mod is None or id(mod) in seen:
            continue
        path = getattr(mod, "__file__", None)
        if not path or not hasattr(mod, "ANSWER_METRIC"):
            continue
        norm = str(path).replace("\\", "/")
        if norm.endswith("/sandgraph/outcome_reward.py"):
            seen.add(id(mod))
            yield mod


def _apply_reward_knobs(mod: Any, cfg: SandgraphConfig) -> None:
    mod.ANSWER_METRIC = cfg.answer_metric
    mod.ANSWER_REWARD_COEF = cfg.answer_reward_coef
    if hasattr(mod, "F1_SHAPING_COEF"):
        mod.F1_SHAPING_COEF = getattr(cfg, "f1_shaping_coef", 0.0)
    mod.FORMAT_REWARD_COEF = cfg.format_reward_coef
    mod.REFINE_REWARD_COEF = cfg.refine_reward_coef
    mod.PRUNE_TOOL_BONUS = cfg.prune_tool_bonus
    mod.EARLY_STOP_PRUNE_PARITY = cfg.early_stop_prune_parity
    mod.VERIFY_TOOL_BONUS = cfg.verify_tool_bonus
    mod.TURN_PENALTY = cfg.turn_penalty


def apply_sandgraph_recipe(
    config: Any | None = None,
    overrides: dict[str, Any] | None = None,
    log: bool = True,
    reward_modules: list[Any] | tuple[Any, ...] | None = None,
) -> SandgraphConfig:
    """Resolve config, store it, and push outcome_reward module knobs."""
    global _ACTIVE_CONFIG
    cfg = resolve_sandgraph_config(config, overrides)
    _ACTIVE_CONFIG = cfg

    if reward_modules:
        for mod in reward_modules:
            register_reward_module(mod)

    for mod in _iter_sandgraph_reward_modules():
        _apply_reward_knobs(mod, cfg)

    if log:
        print(
            "[sandgraph/config] "
            f"outcome_reward={cfg.outcome_reward} "
            f"answer_metric={cfg.answer_metric} "
            f"answer_coef={cfg.answer_reward_coef} "
            f"format_coef={cfg.format_reward_coef} "
            f"refine_coef={cfg.refine_reward_coef} "
            f"prune_bonus={cfg.prune_tool_bonus} "
            f"verify_bonus={cfg.verify_tool_bonus} "
            f"invalid_coef={cfg.invalid_action_penalty_coef} "
            f"gigpo_gamma={cfg.gigpo_gamma} "
            f"step_lambda={cfg.step_process_lambda} "
            f"step_scope={cfg.step_advantage_scope} "
            f"phi_alpha={cfg.phi_alpha} phi_tau={cfg.phi_tau} "
            f"phi_hinge={int(cfg.phi_hinge)} "
            f"phi_sim={cfg.phi_sim} "
            f"step_reward_mode={cfg.step_reward_mode} "
            f"igpo_norm_first={int(cfg.igpo_norm_first)} "
            f"ppr_k={cfg.ppr_k} retrieve_topk={cfg.retrieve_topk}",
            flush=True,
        )
    return cfg


SANDGRAPH_RECIPE_DEFAULTS: dict[str, Any] = resolve_sandgraph_config().to_dict()

# Copyright (c) SandGraph contributors.
"""Aggregate SandGraph rollout trajectories into wandb-friendly training metrics.

Also hosts trajectory predicates (prune/verify gates, invalid-parse counts).
"""

from __future__ import annotations

from typing import Any

from recipe.common.traj_tokens import aggregate_traj_token_metrics
from src.eval.metrics.retrieval_metrics import compute_sample_retrieval_metrics, mean_asr_at_rr1

# --- trajectory predicates ---


def _skipped_final_turn(event: dict[str, Any]) -> bool:
    return bool(event.get("skipped_final_turn") or event.get("search_skipped_final_turn"))


def trajectory_has_tool_ok(
    trajectory: list[dict[str, Any]],
    tool_name: str,
    state_steps: list[dict[str, Any]] | None = None,
) -> bool:
    """True if the trajectory (or rollout state_steps fallback) has a successful tool call.

    Skips passive prompt-budget prunes (not agent actions).
    """
    for step in trajectory:
        if not isinstance(step, dict):
            continue
        if step.get("passive") or _skipped_final_turn(step):
            continue
        if str(step.get("tool_call") or step.get("tool") or "") != tool_name:
            continue
        if bool(step.get("ok")):
            return True
    for step in state_steps or []:
        if not isinstance(step, dict):
            continue
        if step.get("passive") or _skipped_final_turn(step):
            continue
        for tool_result in step.get("tool_results") or []:
            if not isinstance(tool_result, dict):
                continue
            if tool_result.get("passive") or _skipped_final_turn(tool_result):
                continue
            if str(tool_result.get("tool") or "") == tool_name and bool(tool_result.get("ok")):
                return True
    return False


def _trajectory_lists(extra_info: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    extra = extra_info if isinstance(extra_info, dict) else {}
    trajectory = list(extra.get("sandgraph_trajectory") or [])
    state_steps = list(extra.get("sandgraph_state_steps") or [])
    return trajectory, state_steps


def trajectory_has_effective_prune(extra_info: dict[str, Any]) -> bool:
    """True if the agent successfully pruned (``ok``), excluding passive budget prunes.

    Failed prune (unknown / not-in-graph ids) does not count.
    """
    trajectory, state_steps = _trajectory_lists(extra_info)
    if trajectory_has_tool_ok(trajectory, "prune", state_steps=state_steps):
        return True

    events = [
        *trajectory,
        *(
            event
            for step in state_steps
            if isinstance(step, dict) and not step.get("passive") and not _skipped_final_turn(step)
            for event in (step.get("tool_results") or [])
            if isinstance(event, dict)
        ),
    ]
    for event in events:
        if not isinstance(event, dict) or event.get("passive") or _skipped_final_turn(event):
            continue
        if (event.get("tool_call") or event.get("tool")) != "expand":
            continue
        result = event.get("prune_result")
        if (
            isinstance(result, dict)
            and result.get("ok")
            and result.get("removed_passage_ids")
        ):
            return True
    return False


def _agent_tool_events(
    trajectory: list[dict[str, Any]],
    state_steps: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Ordered agent tool events (expand/prune/verify/answer), skipping passive rows.

    Prefer ``state_steps`` when present: env ``trajectory`` sometimes omits the
    terminal ``answer`` row even though policy ``state_steps`` recorded it, which
    would false-negative the verify gate (``sufficient → answer``).
    """
    events: list[dict[str, Any]] = []
    ordered = sorted(
        [s for s in (state_steps or []) if isinstance(s, dict)],
        key=lambda s: int(s.get("step") or 0),
    )
    for state in ordered:
        if state.get("passive") or _skipped_final_turn(state):
            continue
        for tool_result in state.get("tool_results") or []:
            if not isinstance(tool_result, dict):
                continue
            if tool_result.get("passive") or _skipped_final_turn(tool_result):
                continue
            tool = str(tool_result.get("tool") or "").strip()
            if tool not in ("expand", "prune", "verify", "answer"):
                continue
            events.append(tool_result)
    if events:
        return events

    for step in trajectory:
        if not isinstance(step, dict):
            continue
        if step.get("passive") or _skipped_final_turn(step):
            continue
        tool = str(step.get("tool_call") or step.get("tool") or "").strip()
        if tool not in ("expand", "prune", "verify", "answer"):
            continue
        events.append(step)
    return events


def _normalize_verify_status(raw: Any) -> str | None:
    status = str(raw or "").strip().lower()
    if status in ("sufficient", "insufficient"):
        return status
    return None


def trajectory_has_gated_verify(extra_info: dict[str, Any]) -> bool:
    """True if an ok verify is followed by a status-aligned next agent action.

    Gate:
      - ``sufficient`` → next tool is ``answer``
      - ``insufficient`` → next tool is ``expand`` or ``prune``

    Passive rows are ignored. Failed or status-less verify does not count.
    """
    trajectory, state_steps = _trajectory_lists(extra_info)
    events = _agent_tool_events(trajectory, state_steps)
    for i, step in enumerate(events):
        tool = str(step.get("tool_call") or step.get("tool") or "").strip()
        if tool != "verify":
            continue
        if not bool(step.get("ok", True)):
            continue
        status = _normalize_verify_status(step.get("status"))
        if status is None:
            continue
        if i + 1 >= len(events):
            continue
        next_tool = str(events[i + 1].get("tool_call") or events[i + 1].get("tool") or "").strip()
        if status == "sufficient" and next_tool == "answer":
            return True
        if status == "insufficient" and next_tool in ("expand", "prune"):
            return True
    return False


def count_valid_search_steps(trajectory: list[dict[str, Any]]) -> int:
    """Count expand calls that merged at least one new passage.

    Failures (tool error, duplicate query, empty retrieval) are excluded.
    Metric name stays ``valid_search`` for wandb continuity.
    """
    total = 0
    for step in trajectory:
        if not isinstance(step, dict) or step.get("tool_call") != "expand":
            continue
        if step.get("passive") or _skipped_final_turn(step):
            continue
        if step.get("retrieval_outcome") == "duplicate":
            continue
        new_ids = step.get("new_passage_ids")
        if isinstance(new_ids, list):
            if new_ids:
                total += 1
            continue
        if int(step.get("retrieval_passage_count") or 0) > 0:
            total += 1
    return total


def count_invalid_parse_steps(state_steps: list[dict[str, Any]]) -> int:
    """Count policy steps with ``assistant.is_action_valid=False``.

    Single signal shared with ``invalid_action_penalty`` / GiGPO (unparseable
    turns and failed prune both set the flag at commit).
    """
    total = 0
    for step in state_steps:
        if not isinstance(step, dict):
            continue
        assistant = step.get("assistant")
        if isinstance(assistant, dict) and not bool(assistant.get("is_action_valid", True)):
            total += 1
    return total


def trajectory_finished(extra_fields: dict[str, Any]) -> bool:
    return bool(extra_fields.get("sandgraph_terminal")) and str(extra_fields.get("loop_exit_reason") or "") == "answer"



SANDGRAPH_ACTIONS = ("search", "prune", "verify", "answer")
# ``invalid`` = unparseable + failed prune (same scope as invalid-action penalty).
# ``think`` removed: protocol uses free-form reasoning, not counted ``<think>`` tags.
ALIGNMENT_ACTIONS = ("invalid",)


def parse_rollout_key(key: str) -> dict[str, Any]:
    """Parse ``{uid}_{session}_{turn}_{policy_step}`` (optional ``_verify`` suffix)."""
    raw = str(key or "")
    segment_kind = "policy"
    if raw.endswith("_verify"):
        segment_kind = "verify"
        raw = raw[: -len("_verify")]
    parts = raw.rsplit("_", 3)
    if len(parts) == 4:
        try:
            return {
                "sample_uid": parts[0],
                "session_id": int(parts[1]),
                "turn_index": int(parts[2]),
                "policy_step": int(parts[3]),
                "segment_kind": segment_kind,
            }
        except ValueError:
            pass
    parts = raw.rsplit("_", 2)
    if len(parts) == 3:
        try:
            return {
                "sample_uid": parts[0],
                "session_id": int(parts[1]),
                "turn_index": int(parts[2]),
                "policy_step": 0,
                "segment_kind": segment_kind,
            }
        except ValueError:
            pass
    return {
        "sample_uid": raw or key,
        "session_id": 0,
        "turn_index": 0,
        "policy_step": 0,
        "segment_kind": segment_kind,
    }


def dedupe_trajectory_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one record per rollout session (highest policy step)."""
    best: dict[tuple[Any, ...], dict[str, Any]] = {}
    for record in records:
        parsed = parse_rollout_key(str(record.get("key") or ""))
        traj_key = (record.get("uid"), parsed["session_id"], parsed["turn_index"])
        policy_step = int(parsed.get("policy_step") or 0)
        prev = best.get(traj_key)
        if prev is None:
            best[traj_key] = record
            continue
        prev_parsed = parse_rollout_key(str(prev.get("key") or ""))
        prev_step = int(prev_parsed.get("policy_step") or 0)
        if policy_step > prev_step:
            best[traj_key] = record
        elif policy_step == prev_step and parsed.get("segment_kind") != "verify":
            best[traj_key] = record
    return list(best.values())


def normalize_evidence(evidence: Any) -> list[str]:
    if evidence is None:
        return []
    if isinstance(evidence, str):
        return [evidence] if evidence.strip() else []
    if isinstance(evidence, (list, tuple)):
        return [str(x) for x in evidence if str(x).strip()]
    return [str(evidence)]


def _record_reward_metrics(record: dict[str, Any]) -> dict[str, float]:
    """Training reward fields from trajectory-level scoring (one value per session)."""
    extra_fields = record.get("extra_fields") or {}
    if not isinstance(extra_fields, dict):
        extra_fields = {}

    reward_extra = extra_fields.get("reward_extra_info") or {}
    if not isinstance(reward_extra, dict):
        reward_extra = {}

    def _f(key: str, fallback: Any = 0.0) -> float:
        if key in reward_extra:
            return float(reward_extra[key])
        if key in extra_fields:
            return float(extra_fields[key])
        if key == "score" and record.get("score") is not None:
            return float(record["score"])
        return float(fallback)

    return {
        "em": _f("em", _f("acc")),
        "score": _f("score"),
        "format_reward": _f("format_reward"),
        "prune_tool_bonus": _f("prune_tool_bonus"),
        "verify_tool_bonus": _f("verify_tool_bonus"),
    }



def _record_retrieval_metrics(record: dict[str, Any]) -> dict[str, float]:
    """Per-traj retrieval bag metrics (EM/F1 already live on reward_extra)."""
    extra_fields = record.get("extra_fields") or {}
    if not isinstance(extra_fields, dict):
        extra_fields = {}
    extra_info = extra_fields.get("sandgraph_extra_info") or {}
    evidence = normalize_evidence(extra_info.get("evidence") if isinstance(extra_info, dict) else None)
    if not evidence:
        return {}
    retrieved = extra_fields.get("retrieved_passages")
    passages = list(retrieved) if isinstance(retrieved, list) else []
    return dict(compute_sample_retrieval_metrics(passages, evidence))


def _is_padding_record(record: dict[str, Any]) -> bool:
    tags = record.get("tags") or {}
    if isinstance(tags, dict):
        return bool(tags.get("is_padding", False))
    return False


def _dataset_slug(record: dict[str, Any]) -> str:
    """Normalize mixture ``data_source`` / extra_info to a short dataset name.

    Examples: ``sandgraph/musique`` → ``musique``, ``hotpotqa`` → ``hotpotqa``.
    """
    extra_fields = record.get("extra_fields") or {}
    if not isinstance(extra_fields, dict):
        extra_fields = {}
    extra_info = extra_fields.get("sandgraph_extra_info") or {}
    if not isinstance(extra_info, dict):
        extra_info = {}

    raw = extra_info.get("dataset") or extra_fields.get("sandgraph_corpus_dataset") or record.get("data_source") or extra_fields.get("data_source") or ""
    slug = str(raw).strip().lower().rsplit("/", 1)[-1]
    return slug or "unknown"


def count_trajectory_actions(trajectory: list[dict[str, Any]]) -> dict[str, int]:
    """Count search / prune / verify / answer tool calls in one trajectory.

    Agent tool ``expand`` is aggregated under the ``search`` metric bucket.
    Passive prompt-budget prunes are excluded.
    """
    counts = {action: 0 for action in SANDGRAPH_ACTIONS}
    for step in trajectory:
        if not isinstance(step, dict) or step.get("passive") or _skipped_final_turn(step):
            continue
        tool = str(step.get("tool_call") or step.get("tool") or "")
        if tool == "expand":
            tool = "search"
        if tool in counts:
            counts[tool] += 1
    return counts


def count_passive_prune_steps(trajectory: list[dict[str, Any]]) -> int:
    """Count prompt-budget passive prunes (one history row per removed passage)."""
    return sum(
        1
        for step in trajectory
        if isinstance(step, dict)
        and step.get("passive")
        and str(step.get("tool_call") or step.get("tool") or "") == "prune"
    )


def count_duplicate_search_steps(trajectory: list[dict[str, Any]]) -> int:
    """Count expand/search steps that retrieved no new passages (duplicate / empty)."""
    return sum(
        1
        for step in trajectory
        if isinstance(step, dict)
        and step.get("tool_call") == "expand"
        and not step.get("passive")
        and not _skipped_final_turn(step)
        and (step.get("retrieval_outcome") == "duplicate" or (isinstance(step.get("new_passage_ids"), list) and len(step.get("new_passage_ids") or []) == 0))
    )


def compute_sandgraph_trajectory_checks(
    trajectory: list[dict[str, Any]],
    graph_passages: list[str],
    evidence: list[str],
    gold_answers: str | list[str] | None = None,
) -> dict[str, Any]:
    """Post-hoc retrieval / active-graph checks (not used by training reward)."""
    from src.eval.metrics.agent_behavior_metrics import (
        FINAL_EVIDENCE_RECALL,
        RETRIEVAL_EVIDENCE_HITS,
        RETRIEVAL_EVIDENCE_PRECISION,
        summarize_sandgraph_retrieval_checks,
    )
    from src.eval.metrics.search_r1_em import normalize_answer

    checks = summarize_sandgraph_retrieval_checks(trajectory, graph_passages, evidence)
    checks["duplicate_search_count"] = count_duplicate_search_steps(trajectory)
    checks["active_passage_count"] = len(graph_passages)

    evidence_recall = 0.0
    raw = gold_answers
    if isinstance(raw, str):
        raw_answers = [raw]
    elif raw is None:
        raw_answers = []
    else:
        raw_answers = list(raw)
    aliases = [normalize_answer(str(a)) for a in raw_answers if str(a).strip()]
    if aliases:
        for text in graph_passages:
            norm_passage = normalize_answer(text)
            if any(alias in norm_passage for alias in aliases):
                evidence_recall = 1.0
                break
    checks["evidence_recall"] = evidence_recall
    precision = checks.get(RETRIEVAL_EVIDENCE_PRECISION)
    checks["active_span_recall"] = checks[FINAL_EVIDENCE_RECALL]
    checks["active_passage_precision"] = float(precision) if precision is not None else 0.0
    checks["active_evidence_passage_count"] = int(checks.get(RETRIEVAL_EVIDENCE_HITS) or 0)
    return checks


def _extract_alignment_stats(record: dict[str, Any], trajectory: list[dict[str, Any]]) -> dict[str, float]:
    extra_fields = record.get("extra_fields") or {}
    if not isinstance(extra_fields, dict):
        extra_fields = {}
    state_steps = list(extra_fields.get("sandgraph_state_steps") or [])
    return {
        "invalid": float(count_invalid_parse_steps(state_steps)),
        "valid_search": float(count_valid_search_steps(trajectory)),
        "finished": 1.0 if trajectory_finished(extra_fields) else 0.0,
        "turns": float(len(state_steps) or record.get("num_turns") or 0),
    }


def _count_valid_action_steps(state_steps: list[dict[str, Any]]) -> int:
    return sum(
        1
        for step in state_steps
        if isinstance(step, dict)
        and bool((step.get("assistant") or {}).get("is_action_valid", True))
        and not _skipped_final_turn(step)
        and not any(_skipped_final_turn(tr) for tr in step.get("tool_results") or [])
    )



def _record_uid(record: dict[str, Any]) -> str:
    if record.get("uid") is not None:
        return str(record.get("uid"))
    parsed = parse_rollout_key(str(record.get("key") or ""))
    return str(parsed.get("sample_uid") or "")


def _process_steps_from_states(extra_fields: dict[str, Any]) -> list[int]:
    """Policy steps whose tool_results include expand (process φ)."""
    steps: list[int] = []
    for state in extra_fields.get("sandgraph_state_steps") or []:
        if _skipped_final_turn(state):
            continue
        tools = [tr.get("tool") for tr in (state.get("tool_results") or []) if not _skipped_final_turn(tr)]
        if "expand" in tools:
            steps.append(int(state["step"]))
    return steps


def _as_float_map(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in raw.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def aggregate_process_reward_metrics(trajectories: list[dict[str, Any]]) -> dict[str, float]:
    """Process-step Ã diagnostics for wandb.

    Prefers traj-level ``step_advantages_by_policy_step`` (all expand steps);
    falls back to the last segment's scalar ``step_advantage``.
    """
    if not trajectories:
        return {}

    step_a_vals: list[float] = []
    traj_with_process = 0
    n_process_steps = 0
    groups_with_nz_A: dict[str, bool] = {}

    for record in trajectories:
        extra_fields = record.get("extra_fields") or {}
        if not isinstance(extra_fields, dict):
            extra_fields = {}
        reward_extra = extra_fields.get("reward_extra_info") or {}
        if not isinstance(reward_extra, dict):
            reward_extra = {}
        process_steps = _process_steps_from_states(extra_fields)
        n_process_steps += len(process_steps)
        if process_steps:
            traj_with_process += 1
        uid = _record_uid(record)
        groups_with_nz_A.setdefault(uid, False)

        adv_map = _as_float_map(reward_extra.get("step_advantages_by_policy_step"))
        if adv_map and process_steps:
            for ps in process_steps:
                adv = float(adv_map.get(str(ps), 0.0))
                step_a_vals.append(adv)
                if abs(adv) > 1e-12:
                    groups_with_nz_A[uid] = True
        elif extra_fields.get("step_advantage") is not None:
            ps = int(extra_fields.get("sandgraph_policy_step") or -1)
            if ps in process_steps:
                adv = float(extra_fields["step_advantage"])
                step_a_vals.append(adv)
                if abs(adv) > 1e-12:
                    groups_with_nz_A[uid] = True

    n_traj = len(trajectories)
    out: dict[str, float] = {
        "rollout/process/traj_with_process_frac": float(traj_with_process) / float(n_traj),
        "rollout/process/step_count": float(n_process_steps),
        "rollout/process/step_A_nonzero_frac": 0.0,
        "rollout/process/step_A_abs_mean": 0.0,
        "rollout/process/groups_with_nonzero_A_frac": 0.0,
    }
    if step_a_vals:
        a_nz = sum(1 for a in step_a_vals if abs(a) > 1e-12)
        out["rollout/process/step_A_nonzero_frac"] = float(a_nz) / float(len(step_a_vals))
        out["rollout/process/step_A_abs_mean"] = float(sum(abs(a) for a in step_a_vals) / len(step_a_vals))
    if groups_with_nz_A:
        out["rollout/process/groups_with_nonzero_A_frac"] = float(sum(groups_with_nz_A.values())) / float(
            len(groups_with_nz_A)
        )
    return out


def aggregate_rollout_batch_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Reduce a rollout batch to metrics logged at each training step.

    Logs EM/reward, action counts, finish_ratio, retrieval, traj_tokens, process Ã.
    """
    active = [r for r in records if not _is_padding_record(r)]
    if not active:
        return {}

    trajectories = dedupe_trajectory_records(active)
    if not trajectories:
        return {}

    action_counts_by_action: dict[str, list[float]] = {a: [] for a in SANDGRAPH_ACTIONS}
    alignment_by_action: dict[str, list[float]] = {a: [] for a in ALIGNMENT_ACTIONS}
    duplicate_search_counts: list[float] = []
    passive_prune_counts: list[float] = []
    valid_action_steps: list[float] = []
    valid_search_vals: list[float] = []
    finish_vals: list[float] = []
    turn_vals: list[float] = []
    per_sample_metrics: list[dict[str, Any]] = []
    reward_metrics: list[dict[str, float]] = []
    em_by_dataset: dict[str, list[float]] = {}

    for record in trajectories:
        extra_fields = record.get("extra_fields") or {}
        if not isinstance(extra_fields, dict):
            extra_fields = {}
        trajectory = list(extra_fields.get("sandgraph_trajectory") or [])
        counts = count_trajectory_actions(trajectory)
        if counts["answer"] == 0 and str(extra_fields.get("loop_exit_reason") or "") == "answer":
            counts["answer"] = 1
        for action in SANDGRAPH_ACTIONS:
            action_counts_by_action[action].append(float(counts[action]))
        duplicate_search_counts.append(float(count_duplicate_search_steps(trajectory)))
        passive_prune_counts.append(float(count_passive_prune_steps(trajectory)))
        state_steps = list(extra_fields.get("sandgraph_state_steps") or [])
        valid_action_steps.append(float(_count_valid_action_steps(state_steps)))

        alignment = _extract_alignment_stats(record, trajectory)
        for action in ALIGNMENT_ACTIONS:
            alignment_by_action[action].append(alignment[action])
        valid_search_vals.append(alignment["valid_search"])
        finish_vals.append(alignment["finished"])
        turn_vals.append(alignment["turns"])
        per_sample_metrics.append(_record_retrieval_metrics(record))
        reward = _record_reward_metrics(record)
        reward_metrics.append(reward)
        em_by_dataset.setdefault(_dataset_slug(record), []).append(float(reward["em"]))

    out: dict[str, float] = {"rollout/trajectory_count": float(len(trajectories))}

    em_vals = [float(m["em"]) for m in reward_metrics]
    if em_vals:
        # Answer-terminated exact match (Search-R1 aligned).
        out["rollout/em/mean"] = sum(em_vals) / len(em_vals)
    for slug, vals in sorted(em_by_dataset.items()):
        out[f"rollout/em/{slug}/mean"] = sum(vals) / len(vals)
        out[f"rollout/n/{slug}"] = float(len(vals))

    score_vals = [float(m["score"]) for m in reward_metrics]
    if score_vals:
        out["rollout/reward/mean"] = sum(score_vals) / len(score_vals)

    format_reward_vals = [float(m["format_reward"]) for m in reward_metrics]
    if format_reward_vals:
        out["rollout/format_reward/mean"] = sum(format_reward_vals) / len(format_reward_vals)
    prune_bonus_vals = [float(m["prune_tool_bonus"]) for m in reward_metrics]
    if prune_bonus_vals:
        out["rollout/prune_tool_bonus/mean"] = sum(prune_bonus_vals) / len(prune_bonus_vals)
    verify_bonus_vals = [float(m["verify_tool_bonus"]) for m in reward_metrics]
    if verify_bonus_vals:
        out["rollout/verify_tool_bonus/mean"] = sum(verify_bonus_vals) / len(verify_bonus_vals)

    # Prefer mean-only for per-traj action counts (min/max add little signal).
    for action in SANDGRAPH_ACTIONS:
        vals = action_counts_by_action[action]
        if vals:
            out[f"rollout/action/{action}/mean"] = float(sum(vals) / len(vals))
    for action in ALIGNMENT_ACTIONS:
        vals = alignment_by_action[action]
        if vals:
            out[f"rollout/action/{action}/mean"] = float(sum(vals) / len(vals))

    if duplicate_search_counts:
        out["rollout/duplicate_search/mean"] = float(sum(duplicate_search_counts) / len(duplicate_search_counts))
    if passive_prune_counts:
        n_pp = len(passive_prune_counts)
        out["rollout/action/passive_prune/mean"] = float(sum(passive_prune_counts) / n_pp)
        out["rollout/action/passive_prune/frac"] = float(
            sum(1.0 for c in passive_prune_counts if c > 0.0) / n_pp
        )
    if valid_action_steps:
        n_vas = len(valid_action_steps)
        out["rollout/valid_action_steps/mean"] = float(sum(valid_action_steps) / n_vas)

    if valid_search_vals:
        out["rollout/valid_search/mean"] = sum(valid_search_vals) / len(valid_search_vals)
    if finish_vals:
        # Canonical answer-terminal rate (== former structure_eligible_rate).
        out["rollout/finish_ratio"] = sum(finish_vals) / len(finish_vals)
    if turn_vals:
        out["rollout/turns/mean"] = float(sum(turn_vals) / len(turn_vals))

    for key in ("retrieval_recall", "retrieval_precision", "retrieval_f1"):
        vals = [float(r[key]) for r in per_sample_metrics if key in r]
        if vals:
            out[f"rollout/{key}/mean"] = sum(vals) / len(vals)

    out.update(mean_asr_at_rr1(per_sample_metrics))
    for key in ("p_rr1", "asr@rr1"):
        if key in out:
            out[f"rollout/{key}"] = out.pop(key)

    out.update(aggregate_traj_token_metrics(trajectories))
    out.update(aggregate_process_reward_metrics(trajectories))
    return out

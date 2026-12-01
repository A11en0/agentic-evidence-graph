# Copyright (c) SandGraph contributors.
"""Dump record -> ATIF-v1.7 dict. Stdlib only; Harbor is not a training dependency.

``record_to_atif`` auto-picks SandGraph tools, Search-R1 tagged actions, or raw text.
``write_harbor_job`` lays out a jobs/ tree that ``harbor view`` can open.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ATIF_SCHEMA = "ATIF-v1.7"
_SEARCH_R1_STEP = re.compile(
    r"<think>(.*?)</think>"
    r"|<search>(.*?)</search>"
    r"|<information>(.*?)</information>"
    r"|<answer>(.*?)</answer>",
    re.DOTALL | re.IGNORECASE,
)


def record_to_atif(
    record: dict[str, Any],
    *,
    agent_name: str = "sandgraph",
    model_name: str | None = None,
) -> dict[str, Any]:
    extra = _as_dict(record.get("extra_fields"))
    trajectory = _as_list(record.get("sandgraph_trajectory") or extra.get("sandgraph_trajectory"))
    if trajectory:
        steps = _sandgraph_steps(record, extra, trajectory)
    else:
        search_traj = _as_list(
            record.get("search_r1_agent_trajectory") or extra.get("search_r1_agent_trajectory")
        )
        if search_traj:
            steps = _search_r1_steps(record, extra, search_traj)
        else:
            steps = _text_steps(record, extra)
    if not steps:
        steps = [_step(1, "user", _question(record, extra) or "(empty)")]

    reward = _as_dict(record.get("reward") or extra.get("reward_extra_info"))
    metrics = _as_dict(record.get("metrics"))
    session = record.get("session_id")
    if session is None:
        session = extra.get("session_id")
    traj_id = str(record.get("id") or record.get("uid") or extra.get("uid") or "traj")
    if session is not None:
        traj_id = f"{traj_id}__s{session}"

    final_extra = {
        "score": _num(record.get("score", reward.get("score"))),
        "em": _num(metrics.get("em", reward.get("em"))),
        "f1": _num(metrics.get("f1", reward.get("f1"))),
        "advantage": _num(record.get("advantage", reward.get("step_advantage"))),
        "gold_answer": record.get("gold_answer", record.get("gts")),
        "pred_answer": record.get("pred_answer") or extra.get("pred_answer"),
        "loop_exit_reason": reward.get("loop_exit_reason") or extra.get("loop_exit_reason"),
        "prompt_uid": record.get("prompt_uid") or record.get("uid"),
        "session_id": session,
        "sample_id": record.get("id"),
    }
    notes = _notes(final_extra)
    return {
        "schema_version": ATIF_SCHEMA,
        "session_id": str(session) if session is not None else None,
        "trajectory_id": _slug(traj_id),
        "agent": {
            "name": agent_name,
            "version": "rollout-dump",
            "model_name": model_name,
        },
        "steps": steps,
        "notes": notes,
        "final_metrics": {
            "total_steps": len(steps),
            "extra": {k: v for k, v in final_extra.items() if v is not None},
        },
        "extra": {k: v for k, v in final_extra.items() if v is not None},
    }


def iter_dump_records(payload: Any) -> list[dict[str, Any]]:
    """Flatten ``*_grpo_groups.json`` / predictions list / single record."""
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if not isinstance(payload, dict):
        return []
    groups = payload.get("groups")
    if isinstance(groups, list):
        records: list[dict[str, Any]] = []
        for group in groups:
            if not isinstance(group, dict):
                continue
            members = group.get("members") or []
            if not isinstance(members, list):
                continue
            for member in members:
                if not isinstance(member, dict):
                    continue
                row = dict(member)
                row.setdefault("prompt_uid", group.get("prompt_uid"))
                row.setdefault("question", group.get("question") or member.get("question"))
                row["group_mean_score"] = group.get("group_mean_score")
                row["group_std_score"] = group.get("group_std_score")
                records.append(row)
        return records
    predictions = payload.get("predictions")
    if isinstance(predictions, list):
        return [row for row in predictions if isinstance(row, dict)]
    return [payload]


def write_harbor_job(
    records: Iterable[dict[str, Any]],
    out_dir: str | Path,
    *,
    job_name: str,
    agent_name: str = "sandgraph",
    model_name: str | None = None,
    source: str = "rollout-dump",
    started_at: datetime | None = None,
) -> Path:
    """Write ``out_dir/job_name/{config,result}.json`` plus one trial per record."""
    job_dir = Path(out_dir) / _slug(job_name)
    job_dir.mkdir(parents=True, exist_ok=True)
    stamp = started_at or datetime.now(timezone.utc)
    iso = stamp.isoformat()
    job_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"harbor-job:{job_name}"))
    trials: list[dict[str, Any]] = []
    seen: set[str] = set()

    for index, record in enumerate(records):
        trial_name = _trial_name(record, index)
        while trial_name in seen:
            trial_name = f"{trial_name}_{index}"
        seen.add(trial_name)
        trial_dir = job_dir / trial_name
        agent_dir = trial_dir / "agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        atif = record_to_atif(record, agent_name=agent_name, model_name=model_name)
        atif = _drop_none(atif)
        (agent_dir / "trajectory.json").write_text(
            json.dumps(atif, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        extra = _as_dict(atif.get("extra"))
        rewards = {
            key: value
            for key, value in {
                "reward": _num(extra.get("score")),
                "em": _num(extra.get("em")),
                "f1": _num(extra.get("f1")),
            }.items()
            if value is not None
        }
        sample_id = str(record.get("id") or extra.get("sample_id") or trial_name)
        trial_uri = trial_dir.resolve().as_uri()
        trial_config = {
            "task": {"path": sample_id, "source": source},
            "trial_name": trial_name,
            "trials_dir": str(job_dir),
            "job_id": job_id,
            "agent": {
                "name": agent_name,
                "model_name": model_name or f"local/{agent_name}",
            },
            "environment": {"type": "docker"},
        }
        trial_result = {
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"harbor-trial:{job_name}:{trial_name}")),
            "task_name": sample_id,
            "trial_name": trial_name,
            "trial_uri": trial_uri,
            "task_id": {"path": sample_id},
            "source": source,
            "task_checksum": "",
            "config": trial_config,
            "agent_info": {
                "name": agent_name,
                "version": "rollout-dump",
                "model_info": _model_info(model_name or f"local/{agent_name}"),
            },
            "verifier_result": {"rewards": rewards or {"reward": 0.0}},
            "exception_info": None,
            "started_at": iso,
            "finished_at": iso,
        }
        (trial_dir / "config.json").write_text(
            json.dumps(trial_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (trial_dir / "result.json").write_text(
            json.dumps(trial_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (trial_dir / "verifier").mkdir(exist_ok=True)
        (trial_dir / "verifier" / "reward.txt").write_text(
            str((rewards or {}).get("reward", 0.0)) + "\n", encoding="utf-8"
        )
        trials.append(trial_result)

    job_config = {
        "job_name": job_name,
        "jobs_dir": str(Path(out_dir)),
        "n_attempts": 1,
        "agents": [{"name": agent_name, "model_name": model_name or f"local/{agent_name}"}],
        "environment": {"type": "docker"},
        "tasks": [],
    }
    job_result = {
        "id": job_id,
        "started_at": iso,
        "updated_at": iso,
        "finished_at": iso,
        "n_total_trials": len(trials),
        "stats": {
            "n_completed_trials": len(trials),
            "n_errored_trials": 0,
            "n_running_trials": 0,
            "n_pending_trials": 0,
            "n_cancelled_trials": 0,
            "n_retries": 0,
        },
        "trial_results": [],
    }
    (job_dir / "config.json").write_text(
        json.dumps(job_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (job_dir / "result.json").write_text(
        json.dumps(job_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return job_dir


def job_name_from_dump(path: Path) -> str:
    stem = path.stem
    step = stem.replace("_grpo_groups", "").replace("_predictions", "")
    parent = path.parent.name
    if parent and parent not in {".", "rollout", "logs"}:
        return _slug(f"{parent}-step-{step}")
    return _slug(f"step-{step}")


def _render_prompt_messages(messages: Any) -> str | None:
    """Flatten dump ``prompt_messages`` into the policy observation string."""
    if not isinstance(messages, list) or not messages:
        return None
    parts: list[tuple[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = str(message.get("content") or "").strip()
        if not content:
            continue
        parts.append((str(message.get("role") or "user"), content))
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0][1]
    return "\n\n".join(f"[{role}]\n{content}" for role, content in parts)


def _state_steps_by_policy(record: dict[str, Any], extra: dict[str, Any]) -> dict[int, dict[str, Any]]:
    indexed: dict[int, dict[str, Any]] = {}
    raw_steps = _as_list(record.get("sandgraph_state_steps") or extra.get("sandgraph_state_steps"))
    for i, row in enumerate(raw_steps, start=1):
        if not isinstance(row, dict):
            continue
        key = row.get("step", i)
        try:
            policy_i = int(key)
        except (TypeError, ValueError):
            policy_i = i
        indexed[policy_i] = row
    return indexed


def _sandgraph_steps(
    record: dict[str, Any], extra: dict[str, Any], trajectory: list[Any]
) -> list[dict[str, Any]]:
    question = _question(record, extra)
    steps = [_step(1, "user", question or "(empty question)")]
    reward = _as_dict(record.get("reward") or extra.get("reward_extra_info"))
    r_map = _as_dict(reward.get("step_rewards_by_policy_step"))
    R_map = _as_dict(reward.get("step_returns_by_policy_step"))
    a_map = _as_dict(reward.get("step_advantages_by_policy_step"))
    key_map = _as_dict(reward.get("step_anchor_keys_by_policy_step"))
    state_by_policy = _state_steps_by_policy(record, extra)
    # ``step_*_by_policy_step`` keys match sandgraph_state_steps, which skip
    # passive seed expands. Index policy steps separately from trajectory rows.
    policy_i = 0
    for traj_i, raw in enumerate(trajectory, start=1):
        if not isinstance(raw, dict):
            continue
        passive = bool(raw.get("passive"))
        if not passive:
            policy_i += 1
        tool = str(raw.get("tool_call") or raw.get("tool") or "tool")
        call_id = f"call-{traj_i}"
        arguments = raw.get("arguments") if isinstance(raw.get("arguments"), dict) else {}
        obs_text, obs_extra = _sandgraph_observation(raw)
        if passive:
            step_metrics = {k: v for k, v in {"ok": raw.get("ok"), "passive": True}.items() if v is not None}
            step_extra: dict[str, Any] = {"ok": raw.get("ok"), "passive": True}
        else:
            step_metrics = {
                k: v
                for k, v in {
                    "ok": raw.get("ok"),
                    "r_t": _num(r_map.get(str(policy_i), r_map.get(policy_i))),
                    "R_t": _num(R_map.get(str(policy_i), R_map.get(policy_i))),
                    "advantage": _num(a_map.get(str(policy_i), a_map.get(policy_i))),
                    "anchor_key": key_map.get(str(policy_i), key_map.get(policy_i)),
                }.items()
                if v is not None
            }
            prompt = _render_prompt_messages((state_by_policy.get(policy_i) or {}).get("prompt_messages"))
            step_extra = {"ok": raw.get("ok"), "policy_step": policy_i, "prompt": prompt}
        message = str(raw.get("generation") or "").strip() or f"<{tool}>"
        steps.append(
            {
                "step_id": len(steps) + 1,
                "source": "agent",
                "message": message,
                "reasoning_content": str(raw.get("thinking") or "").strip() or None,
                "tool_calls": [
                    {
                        "tool_call_id": call_id,
                        "function_name": tool,
                        "arguments": arguments,
                    }
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": call_id,
                            "content": obs_text,
                            "extra": obs_extra or None,
                        }
                    ]
                },
                "metrics": {"extra": step_metrics} if step_metrics else None,
                "extra": step_extra,
            }
        )
    return [_drop_none(step) for step in steps]


def _sandgraph_observation(step: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    tool = str(step.get("tool_call") or step.get("tool") or "")
    extra: dict[str, Any] = {"ok": step.get("ok")}
    if step.get("passive"):
        extra["passive"] = True
    if step.get("error"):
        extra["error"] = step["error"]
    if tool == "expand":
        ids = list(step.get("new_passage_ids") or [])
        texts = list(step.get("retrieval_passage_texts") or [])
        extra["new_passage_ids"] = ids
        extra["retrieval_outcome"] = step.get("retrieval_outcome")
        lines = [f"ok={step.get('ok')} added {len(ids)} passages"]
        if step.get("passive"):
            lines[0] += " (passive seed)"
        for pid, text in zip(ids, texts):
            lines.append(f"{pid}: {text}")
        if ids and not texts:
            lines.append(", ".join(str(x) for x in ids))
        return "\n".join(lines), extra
    if tool == "prune":
        removed = list(step.get("removed_passage_ids") or [])
        extra["removed_passage_ids"] = removed
        return f"ok={step.get('ok')} removed {', '.join(removed) if removed else '(none)'}", extra
    if tool == "verify":
        extra["status"] = step.get("status")
        return f"ok={step.get('ok')} status={step.get('status')}", extra
    if tool == "answer":
        args = step.get("arguments") if isinstance(step.get("arguments"), dict) else {}
        answer = args.get("final_answer") or ""
        extra["final_answer"] = answer
        return f"ok={step.get('ok')} answer={answer}", extra
    return f"ok={step.get('ok')}", extra


def _search_r1_steps(
    record: dict[str, Any], extra: dict[str, Any], trajectory: list[Any]
) -> list[dict[str, Any]]:
    question = _question(record, extra)
    steps = [_step(1, "user", question or "(empty question)")]
    pending_search: dict[str, Any] | None = None
    call_i = 0

    def flush_search(observation: str | None = None) -> None:
        nonlocal pending_search, call_i
        if pending_search is None:
            return
        call_i += 1
        call_id = f"call-{call_i}"
        query = str(pending_search.get("query") or "")
        agent_step: dict[str, Any] = {
            "step_id": len(steps) + 1,
            "source": "agent",
            "message": f"<search>{query}</search>",
            "tool_calls": [
                {
                    "tool_call_id": call_id,
                    "function_name": "search",
                    "arguments": {"query": query},
                }
            ],
        }
        if observation is not None:
            agent_step["observation"] = {
                "results": [{"source_call_id": call_id, "content": observation}]
            }
        steps.append(agent_step)
        pending_search = None

    for raw in trajectory:
        if not isinstance(raw, dict):
            continue
        action = str(raw.get("action") or "")
        if action == "think":
            flush_search()
            content = str(raw.get("content") or "").strip()
            if content:
                steps.append(
                    {
                        "step_id": len(steps) + 1,
                        "source": "agent",
                        "message": f"<think>{content}</think>",
                        "reasoning_content": content,
                    }
                )
        elif action == "search":
            flush_search()
            pending_search = raw
        elif action == "observe":
            flush_search(str(raw.get("content") or ""))
        elif action == "answer":
            flush_search()
            content = str(raw.get("content") or "").strip()
            call_i += 1
            call_id = f"call-{call_i}"
            steps.append(
                {
                    "step_id": len(steps) + 1,
                    "source": "agent",
                    "message": f"<answer>{content}</answer>",
                    "tool_calls": [
                        {
                            "tool_call_id": call_id,
                            "function_name": "answer",
                            "arguments": {"final_answer": content},
                        }
                    ],
                    "observation": {
                        "results": [{"source_call_id": call_id, "content": content}]
                    },
                }
            )
    flush_search()
    return [_drop_none(step) for step in steps]


def _text_steps(record: dict[str, Any], extra: dict[str, Any]) -> list[dict[str, Any]]:
    question = _question(record, extra)
    output = str(record.get("output") or extra.get("output") or "").strip()
    parsed = _parse_tagged_output(output) if output else []
    if parsed:
        return _search_r1_steps(record, extra, parsed)
    steps = [_step(1, "user", question or "(empty question)")]
    if output:
        steps.append(_step(2, "agent", output))
    pred = str(record.get("pred_answer") or extra.get("pred_answer") or "").strip()
    if pred and pred not in output:
        steps.append(_step(len(steps) + 1, "agent", pred))
    return steps


def _parse_tagged_output(output: str) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for match in _SEARCH_R1_STEP.finditer(output):
        think, search, info, answer = match.groups()
        if think is not None and think.strip():
            steps.append({"action": "think", "content": think.strip()})
        elif search is not None and search.strip():
            steps.append({"action": "search", "query": search.strip()})
        elif info is not None and info.strip():
            steps.append({"action": "observe", "content": info.strip()})
        elif answer is not None and answer.strip():
            steps.append({"action": "answer", "content": answer.strip()})
    return steps


def _question(record: dict[str, Any], extra: dict[str, Any]) -> str:
    for value in (
        record.get("question"),
        extra.get("sandgraph_question"),
        extra.get("question"),
    ):
        text = str(value or "").strip()
        if text:
            return text
    return ""


def _step(step_id: int, source: str, message: str) -> dict[str, Any]:
    return {"step_id": step_id, "source": source, "message": message}


def _trial_name(record: dict[str, Any], index: int) -> str:
    sample_id = str(record.get("id") or record.get("uid") or f"sample-{index}")
    session = record.get("session_id")
    base = _slug(sample_id, 64)
    if session is None:
        return f"{base}__{index}"
    return f"{base}__s{session}"


def _model_info(model_name: str) -> dict[str, str]:
    if "/" in model_name:
        provider, name = model_name.split("/", 1)
        return {"name": name, "provider": provider}
    return {"name": model_name, "provider": "local"}


def _notes(extra: dict[str, Any]) -> str:
    parts = []
    if extra.get("gold_answer") is not None:
        parts.append(f"gold={extra['gold_answer']}")
    if extra.get("pred_answer"):
        parts.append(f"pred={extra['pred_answer']}")
    if extra.get("em") is not None:
        parts.append(f"EM={extra['em']}")
    if extra.get("f1") is not None:
        parts.append(f"F1={extra['f1']}")
    if extra.get("score") is not None:
        parts.append(f"score={extra['score']}")
    if extra.get("advantage") is not None:
        parts.append(f"A={extra['advantage']}")
    return " · ".join(parts)


def _slug(text: str, max_len: int = 80) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._-")
    return (cleaned or "trial")[:max_len]


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _drop_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_none(v) for v in value]
    return value

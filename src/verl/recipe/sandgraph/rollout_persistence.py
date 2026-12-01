# Copyright (c) SandGraph contributors.
"""Persist rollout samples after each training step (predictions by default; optional full JSONL)."""

from __future__ import annotations

import json
import os
import random
from typing import Any

import numpy as np
import transfer_queue as tq
from transfer_queue import KVBatchMeta

from recipe.common.rollout_run_dirs import (
    experiment_ckpt_base_dir,
    resolve_experiment_run_dirs,
    save_rollout_run_meta,
)
import recipe.sandgraph.outcome_reward as sandgraph_reward
from recipe.sandgraph.config import get_sandgraph_config
from recipe.sandgraph.rollout_metrics import (
    compute_sandgraph_trajectory_checks,
    dedupe_trajectory_records,
    normalize_evidence as _normalize_evidence,
    parse_rollout_key as _parse_key,
)
from src.eval.metrics.qa_metrics import sample_em, sample_token_f1
from src.eval.metrics.retrieval_metrics import compute_sample_retrieval_metrics
from src.eval.predictions import _gold_answer_field
from src.pipeline.prompt import PROTOCOL_ID

DEFAULT_PREDICTIONS_SAMPLE_SIZE = 100
DEFAULT_PREDICTIONS_N_GROUPS = 40
DEFAULT_ROLLOUT_N = 4
PREDICTIONS_SAMPLE_SEED = 42
GRPO_ADV_EPSILON = 1e-6


def reward_ladder_config() -> dict[str, Any]:
    """Run-level outcome-reward coefficients (log once per dump, not per sample)."""
    outcome = "f1" if sandgraph_reward.ANSWER_METRIC == "token-f1" else "em"
    return {
        "outcome_reward": outcome,
        "answer_metric": sandgraph_reward.ANSWER_METRIC,
        "answer_reward_coef": sandgraph_reward.ANSWER_REWARD_COEF,
        "format_reward_coef": sandgraph_reward.FORMAT_REWARD_COEF,
        "refine_reward_coef": sandgraph_reward.REFINE_REWARD_COEF,
        "prune_tool_bonus": sandgraph_reward.PRUNE_TOOL_BONUS,
        "verify_tool_bonus": sandgraph_reward.VERIFY_TOOL_BONUS,
        "invalid_action_penalty_coef": float(get_sandgraph_config().invalid_action_penalty_coef),
    }


def _resolve_trajectory_checks(
    extra_fields: dict[str, Any],
    *,
    gold_answers: str | list[str] | None = None,
    evidence: list[str] | None = None,
) -> dict[str, Any]:
    """Prefer cached checks; otherwise compute from trajectory + retrieved bag."""
    cached = extra_fields.get("sandgraph_trajectory_checks")
    if isinstance(cached, dict) and cached:
        return cached
    trajectory = list(extra_fields.get("sandgraph_trajectory") or [])
    graph_passages = list(extra_fields.get("retrieved_passages") or [])
    return compute_sandgraph_trajectory_checks(
        trajectory,
        graph_passages,
        list(evidence or []),
        gold_answers=gold_answers,
    )


def build_reward_summary(
    record: dict[str, Any],
    extra_fields: dict[str, Any] | None,
) -> dict[str, Any]:
    """Per-sample training reward fields for trajectory / prediction JSON."""
    extra_fields = extra_fields if isinstance(extra_fields, dict) else {}
    reward_extra = extra_fields.get("reward_extra_info") or {}
    if not isinstance(reward_extra, dict):
        reward_extra = {}
    reward_model = extra_fields.get("reward_model") or {}
    gold = record.get("gts")
    if gold is None and isinstance(reward_model, dict):
        gold = reward_model.get("ground_truth")
    extra_info = extra_fields.get("sandgraph_extra_info") or {}
    evidence = _normalize_evidence(extra_info.get("evidence")) if isinstance(extra_info, dict) else []
    checks = _resolve_trajectory_checks(extra_fields, gold_answers=gold, evidence=evidence)

    def _f(key: str, default: float = 0.0) -> float:
        return float(reward_extra.get(key, default) or 0.0)

    summary: dict[str, Any] = {
        "score": float(record.get("score", reward_extra.get("score")) or 0.0),
        "em": _f("em"),
        "f1": _f("f1"),
        "answer_metric": str(reward_extra.get("answer_metric") or sandgraph_reward.ANSWER_METRIC),
        "answer_score": _f("answer_score"),
        "answer_reward": _f("answer_reward"),
        "format_reward": _f("format_reward"),
        "refine_reward": _f("refine_reward"),
        "prune_tool_bonus": _f("prune_tool_bonus"),
        "verify_tool_bonus": _f("verify_tool_bonus"),
        "structure_format": _f("structure_format"),
        "evidence_recall": float(checks.get("evidence_recall") or 0.0),
        "duplicate_search_count": float(checks.get("duplicate_search_count") or 0.0),
        "loop_exit_reason": str(
            reward_extra.get("loop_exit_reason") or extra_fields.get("loop_exit_reason") or ""
        ),
        "sandgraph_terminal": bool(extra_fields.get("sandgraph_terminal")),
    }
    if extra_fields.get("step_advantage") is not None:
        summary["step_advantage"] = extra_fields["step_advantage"]
    # Per-traj GiGPO maps (written by ``calculate_gigpo_step_advantages_for_prompt_group``).
    for key in (
        "step_rewards_by_policy_step",
        "step_returns_by_policy_step",
        "step_advantages_by_policy_step",
        "step_anchor_keys_by_policy_step",
        "step_advantage_scope",
    ):
        if reward_extra.get(key) is not None:
            summary[key] = reward_extra[key]
    return summary


TRAJECTORY_FIELDS = [
    "uid",
    "prompts",
    "responses",
    "attention_mask",
    "rm_scores",
    "reward_model",
    "data_source",
    "num_turns",
    "extra_fields",
    "raw_prompt",
    "index",
    "global_steps",
    "validate",
]


def _sort_indices(keys: list[str]) -> list[int]:
    sort_keys = [_parse_key(key) for key in keys]
    return sorted(
        range(len(keys)),
        key=lambda i: (
            sort_keys[i]["sample_uid"],
            sort_keys[i]["session_id"],
            sort_keys[i]["turn_index"],
            sort_keys[i]["policy_step"],
            0 if sort_keys[i].get("segment_kind") != "verify" else 1,
        ),
    )


# Omit from rollout JSON dumps (very large; φ training reads live traj, not dumps).
_DUMP_OMIT_KEYS = frozenset({"retrieval_passage_embeddings"})


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items() if str(k) not in _DUMP_OMIT_KEYS}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def _extract_sandgraph_metadata(extra_fields: dict | None) -> dict[str, Any]:
    if not extra_fields or not isinstance(extra_fields, dict):
        return {}
    keys = (
        "sandgraph_question",
        "sandgraph_question_entities",
        "sandgraph_corpus_dataset",
        "sandgraph_terminal",
        "pred_answer",
        "loop_exit_reason",
        "reward_extra_info",
        "session_id",
    )
    return {k: extra_fields[k] for k in keys if k in extra_fields}


def _decode_padded_prompt_response_rows(tokenizer, prompts, responses, attention_mask) -> tuple[list[str], list[str]]:
    """Decode only non-padding tokens (SandGraph left-pads prompts, right-pads responses)."""
    prompt_cap = int(prompts.shape[-1])
    response_cap = int(responses.shape[-1])
    inputs: list[str] = []
    outputs: list[str] = []
    for row in range(int(prompts.shape[0])):
        attn = attention_mask[row]
        prompt_ids = prompts[row][attn[:prompt_cap].bool()]
        response_ids = responses[row][attn[prompt_cap : prompt_cap + response_cap].bool()]
        inputs.append(tokenizer.decode(prompt_ids, skip_special_tokens=True))
        outputs.append(tokenizer.decode(response_ids, skip_special_tokens=True))
    return inputs, outputs


def collect_trajectory_records(batch: KVBatchMeta, tokenizer) -> list[dict]:
    """Fetch all trajectories for a rollout batch from TransferQueue."""
    data = tq.kv_batch_get(
        keys=batch.keys,
        partition_id=batch.partition_id,
        select_fields=TRAJECTORY_FIELDS,
    )
    pad_id = tokenizer.pad_token_id
    data["prompts"] = data["prompts"].to_padded_tensor(padding=pad_id)
    data["responses"] = data["responses"].to_padded_tensor(padding=pad_id)
    if "attention_mask" in data.keys():
        data["attention_mask"] = data["attention_mask"].to_padded_tensor(padding=0)

    uids = data.pop("uid").tolist()
    if "attention_mask" in data.keys():
        inputs, outputs = _decode_padded_prompt_response_rows(tokenizer, data["prompts"], data["responses"], data.pop("attention_mask"))
    else:
        inputs = [tokenizer.decode(ids, skip_special_tokens=True) for ids in data["prompts"]]
        outputs = [tokenizer.decode(ids, skip_special_tokens=True) for ids in data["responses"]]
    scores = data["rm_scores"].sum(dim=1).tolist()

    extra_fields_list = data.pop("extra_fields", None)
    extra_fields_list = extra_fields_list.tolist() if extra_fields_list is not None else [None] * len(batch.keys)

    reward_model = data.pop("reward_model", None)
    if reward_model is not None:
        gts = [item.get("ground_truth", None) if isinstance(item, dict) else None for item in reward_model.tolist()]
    else:
        gts = [None] * len(batch.keys)

    num_turns = data.pop("num_turns", None)
    num_turns_list = num_turns.tolist() if num_turns is not None else [None] * len(batch.keys)

    data_sources = data.pop("data_source", None)
    data_source_list = data_sources.tolist() if data_sources is not None else ["unknown"] * len(batch.keys)

    global_steps_field = data.pop("global_steps", None)
    global_steps_list = global_steps_field.tolist() if global_steps_field is not None else [None] * len(batch.keys)

    sorted_indices = _sort_indices(batch.keys)
    records: list[dict] = []
    for idx in sorted_indices:
        key = batch.keys[idx]
        tags = batch.tags[idx] if batch.tags and idx < len(batch.tags) else {}
        extra_fields = extra_fields_list[idx] if idx < len(extra_fields_list) else None
        if extra_fields is not None and not isinstance(extra_fields, dict):
            extra_fields = {}

        step = global_steps_list[idx]
        if step is None and isinstance(tags, dict):
            step = tags.get("global_steps")

        record = {
            "key": key,
            **_parse_key(key),
            "tags": _to_jsonable(tags),
            "step": step,
            "uid": uids[idx],
            "input": inputs[idx],
            "output": outputs[idx],
            "score": scores[idx],
            "gts": gts[idx],
            "num_turns": num_turns_list[idx],
            "data_source": data_source_list[idx],
            "reward": _to_jsonable(build_reward_summary({"gts": gts[idx], "score": scores[idx]}, extra_fields)),
            "sandgraph": _to_jsonable(_extract_sandgraph_metadata(extra_fields)),
            "extra_fields": _to_jsonable(extra_fields),
        }
        records.append(record)
    return records


def write_trajectory_records(
    records: list[dict],
    dump_path: str,
    global_steps: int,
    dump_jsonl: bool = False,
    predictions_sample_size: int = DEFAULT_PREDICTIONS_SAMPLE_SIZE,
    predictions_n_groups: int = DEFAULT_PREDICTIONS_N_GROUPS,
    rollout_n: int = DEFAULT_ROLLOUT_N,
) -> str:
    """Write rollout dump for one training step.

    Prefer ``{global_steps}_grpo_groups.json`` when ``predictions_n_groups > 0`` (GRPO-aligned
    prompt groups with offline advantage). Legacy flat ``{global_steps}_predictions.json`` is
    written only when ``predictions_sample_size > 0``.
    """
    os.makedirs(dump_path, exist_ok=True)
    jsonl_path = ""
    if dump_jsonl:
        jsonl_path = os.path.join(dump_path, f"{global_steps}.jsonl")
        with open(jsonl_path, "w") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Dumped {len(records)} rollout trajectories to {jsonl_path}")

    if predictions_n_groups > 0:
        groups_path = write_grpo_groups_json(
            records,
            dump_path,
            global_steps,
            n_groups=predictions_n_groups,
            rollout_n=rollout_n,
        )
        print(f"Dumped {predictions_n_groups} GRPO groups ({predictions_n_groups * rollout_n} trajectories) to {groups_path}")
        return groups_path

    if predictions_sample_size > 0:
        pred_path = write_sampled_predictions_json(
            records,
            dump_path,
            global_steps,
            sample_size=predictions_sample_size,
        )
        print(f"Dumped {min(predictions_sample_size, len(records))} sampled predictions to {pred_path}")
        return pred_path
    return jsonl_path


def _resolve_sample_id(extra_fields: dict[str, Any], record: dict[str, Any]) -> str:
    extra_info = extra_fields.get("sandgraph_extra_info") or {}
    dataset = str(extra_info.get("dataset") or extra_fields.get("sandgraph_corpus_dataset") or "unknown")
    question_id = extra_info.get("question_id")
    if question_id is not None and str(question_id).strip():
        return f"{dataset}:{question_id}"
    data_source = str(extra_fields.get("data_source") or record.get("data_source") or "")
    if data_source:
        return data_source.replace("/", ":")
    return str(record.get("key") or record.get("uid") or "unknown")


def _build_agent_meta(
    extra_fields: dict[str, Any],
    record: dict[str, Any],
    *,
    checks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checks = checks if isinstance(checks, dict) else _resolve_trajectory_checks(extra_fields)
    turns = record.get("num_turns")
    meta: dict[str, Any] = {
        "turns": turns,
        "policy_steps": turns,
        "protocol": PROTOCOL_ID,
    }
    for key in (
        "retrieval_steps",
        "retrieval_evidence_hits",
        "retrieval_evidence_precision",
        "evidence_recall",
        "active_span_recall",
        "active_passage_count",
        "duplicate_search_count",
    ):
        if key in checks:
            meta[key] = checks[key]
    return meta


def _build_metrics(
    pred_answer: str,
    gold_answer: str | list[str],
    retrieval_passages: list[str],
    evidence: list[str],
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "em": sample_em(pred_answer, gold_answer),
        "f1": sample_token_f1(pred_answer, gold_answer),
    }
    if evidence:
        metrics.update(compute_sample_retrieval_metrics(retrieval_passages, evidence))
    return metrics


def _export_state_steps(steps: list[Any]) -> list[dict[str, Any]]:
    """Rollout export: drop bulky per-step graph observation text."""
    exported: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        row = dict(step)
        row.pop("state_observation", None)
        # Keep compact per-step dumps; drop bulky graph observation text.
        exported.append(row)
    return exported


def record_to_prediction(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a rollout dump record into eval-style ``predictions.json`` row."""
    extra_fields = _to_jsonable(record.get("extra_fields") or {})
    if not isinstance(extra_fields, dict):
        extra_fields = {}

    extra_info = extra_fields.get("sandgraph_extra_info") or {}
    reward_model = extra_fields.get("reward_model") or {}
    gold_answer = record.get("gts")
    if gold_answer is None and isinstance(reward_model, dict):
        gold_answer = reward_model.get("ground_truth")
    # Keep multi-alias golds as list; str([...]) breaks EM/F1 alias matching.
    gold_answer = _gold_answer_field(gold_answer)

    pred_answer = str(extra_fields.get("pred_answer") or "")
    question = str(extra_fields.get("sandgraph_question") or extra_info.get("question") or record.get("input") or "")
    q_entities = extra_fields.get("sandgraph_question_entities")
    if not isinstance(q_entities, list):
        q_entities = []
    evidence = _normalize_evidence(extra_info.get("evidence"))
    retrieved = extra_fields.get("retrieved_passages")
    retrieved_passages = list(retrieved) if isinstance(retrieved, list) else []
    trajectory = list(extra_fields.get("sandgraph_trajectory") or [])
    state_steps = _export_state_steps(list(extra_fields.get("sandgraph_state_steps") or []))
    raw_prompt = list(extra_fields.get("raw_prompt") or [])
    messages = state_steps or [dict(m) for m in raw_prompt if isinstance(m, dict)]

    metrics = _build_metrics(pred_answer, gold_answer, retrieved_passages, evidence)
    checks = _resolve_trajectory_checks(
        extra_fields, gold_answers=gold_answer, evidence=evidence
    )
    extra_fields["sandgraph_trajectory_checks"] = checks
    reward = build_reward_summary(record, extra_fields)
    row: dict[str, Any] = {
        "question": question,
        "sandgraph_question_entities": [str(e) for e in q_entities if str(e).strip()],
        "gold_answer": gold_answer,
        "pred_answer": pred_answer,
        "retrieved_passages": retrieved_passages,
        "evidence": evidence,
        "metrics": metrics,
        "reward": reward,
        "id": _resolve_sample_id(extra_fields, record),
        "sandgraph_trajectory": trajectory,
        "sandgraph_state_steps": state_steps,
        "sandgraph_messages": messages,
        "sandgraph_agent_meta": _build_agent_meta(extra_fields, record, checks=checks),
        "rollout_key": record.get("key"),
        "rollout_step": record.get("step"),
        "rollout_score": record.get("score"),
        "session_id": record.get("session_id"),
    }
    return row


def sample_records(records: list[dict], sample_size: int, seed: int = PREDICTIONS_SAMPLE_SEED) -> list[dict]:
    records = dedupe_trajectory_records(records)
    if sample_size <= 0 or len(records) <= sample_size:
        return list(records)
    rng = random.Random(seed)
    indices = rng.sample(range(len(records)), sample_size)
    indices.sort()
    return [records[i] for i in indices]


def _group_deduped_records(records: list[dict]) -> dict[str, dict[int, dict]]:
    """Map prompt uid -> session_id -> final-step record."""
    grouped: dict[str, dict[int, dict]] = {}
    for record in dedupe_trajectory_records(records):
        parsed = _parse_key(str(record.get("key") or ""))
        prompt_uid = str(record.get("uid") or parsed["sample_uid"])
        session_id = int(parsed["session_id"])
        grouped.setdefault(prompt_uid, {})[session_id] = record
    return grouped


def sample_grpo_groups(
    records: list[dict],
    n_groups: int,
    rollout_n: int = DEFAULT_ROLLOUT_N,
) -> list[list[dict]]:
    """Sample complete GRPO groups sorted by question_id: head + tail prefix.

    Takes the first ``n_groups // 2`` and last ``n_groups - head`` groups so a
    lexicographic id bias (e.g. all ``hotpotqa:`` before ``nq:``) still yields
    both ends of the mixture. Default ``n_groups=40`` → 20 + 20.
    """
    if n_groups <= 0:
        return []
    by_uid = _group_deduped_records(records)
    complete_uids = [uid for uid, sessions in by_uid.items() if all(session_id in sessions for session_id in range(rollout_n))]
    complete_uids.sort(key=lambda uid: _resolve_sample_id(by_uid[uid][0].get("extra_fields") or {}, by_uid[uid][0]))
    if len(complete_uids) <= n_groups:
        selected = complete_uids
    else:
        head = n_groups // 2
        tail = n_groups - head
        selected = []
        seen: set[str] = set()
        for uid in complete_uids[:head] + complete_uids[-tail:]:
            if uid in seen:
                continue
            seen.add(uid)
            selected.append(uid)
    return [[by_uid[uid][session_id] for session_id in range(rollout_n)] for uid in selected]


def _grpo_group_std(scores: list[float]) -> float:
    """Sample std (ddof=1), matching ``torch.std`` default in verl GRPO."""
    if len(scores) <= 1:
        return 0.0
    mean = sum(scores) / len(scores)
    variance = sum((score - mean) ** 2 for score in scores) / (len(scores) - 1)
    return variance**0.5


def compute_grpo_advantages(
    scores: list[float],
    norm_by_std: bool = True,
    epsilon: float = GRPO_ADV_EPSILON,
) -> list[float]:
    """Offline GRPO outcome advantage (matches ``compute_grpo_outcome_advantage``)."""
    if not scores:
        return []
    if len(scores) == 1:
        return [0.0]
    mean = sum(scores) / len(scores)
    if not norm_by_std:
        return [score - mean for score in scores]
    std = _grpo_group_std(scores)
    return [(score - mean) / (std + epsilon) for score in scores]


def write_grpo_groups_json(
    records: list[dict],
    dump_path: str,
    global_steps: int,
    n_groups: int = DEFAULT_PREDICTIONS_N_GROUPS,
    rollout_n: int = DEFAULT_ROLLOUT_N,
) -> str:
    """Write ``{dump_path}/{global_steps}_grpo_groups.json`` with offline GRPO advantages."""
    os.makedirs(dump_path, exist_ok=True)
    sampled_groups = sample_grpo_groups(
        records,
        n_groups,
        rollout_n,
    )
    groups_out: list[dict[str, Any]] = []
    for members in sampled_groups:
        scores = [float(member.get("score") or 0.0) for member in members]
        mean = sum(scores) / len(scores) if scores else 0.0
        std = _grpo_group_std(scores)
        advantages = compute_grpo_advantages(scores)
        member_rows: list[dict[str, Any]] = []
        for member, advantage in zip(members, advantages, strict=True):
            row = record_to_prediction(member)
            parsed = _parse_key(str(member.get("key") or ""))
            row["session_id"] = parsed["session_id"]
            row["prompt_uid"] = str(member.get("uid") or parsed["sample_uid"])
            row["advantage"] = advantage
            member_rows.append(row)
        groups_out.append(
            {
                "prompt_uid": str(members[0].get("uid") or _parse_key(str(members[0].get("key") or ""))["sample_uid"]),
                "question": member_rows[0].get("question", ""),
                "group_mean_score": mean,
                "group_std_score": std,
                "members": member_rows,
            }
        )

    filename = os.path.join(dump_path, f"{global_steps}_grpo_groups.json")
    payload = {
        "global_steps": global_steps,
        "rollout_n": rollout_n,
        "n_groups": len(groups_out),
        "reward_ladder": reward_ladder_config(),
        "groups": groups_out,
    }
    print(
        f"[sandgraph/rollout] step={global_steps} reward_ladder={json.dumps(payload['reward_ladder'], ensure_ascii=False)}",
        flush=True,
    )
    with open(filename, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return filename


def write_sampled_predictions_json(
    records: list[dict],
    dump_path: str,
    global_steps: int,
    sample_size: int = DEFAULT_PREDICTIONS_SAMPLE_SIZE,
) -> str:
    """Write ``{dump_path}/{global_steps}_predictions.json`` (eval-style, sampled)."""
    os.makedirs(dump_path, exist_ok=True)
    sampled = sample_records(records, sample_size)
    predictions = [record_to_prediction(record) for record in sampled]
    filename = os.path.join(dump_path, f"{global_steps}_predictions.json")
    ladder = reward_ladder_config()
    print(
        f"[sandgraph/rollout] step={global_steps} reward_ladder={json.dumps(ladder, ensure_ascii=False)}",
        flush=True,
    )
    with open(filename, "w") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return filename

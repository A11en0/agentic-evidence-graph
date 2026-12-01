# Copyright (c) SandGraph contributors.
"""Write batched rollout outputs into TransferQueue (AgentLoopWorkerTQ-compatible)."""

from __future__ import annotations

from typing import Any

import torch
import transfer_queue as tq

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.utils.tensordict_utils import list_of_dict_to_tensordict


def pad_token_ids(tokenizer, tokens: list[int], max_length: int, padding_side: str) -> dict[str, torch.Tensor]:
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    if not tokens:
        input_ids = torch.full((1, max_length), int(pad_id), dtype=torch.long)
        attention_mask = torch.zeros((1, max_length), dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    tokenizer.padding_side = padding_side
    padded = tokenizer.pad(
        {"input_ids": tokens},
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
        return_attention_mask=True,
    )
    input_ids = padded["input_ids"]
    attention_mask = padded["attention_mask"]
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
        attention_mask = attention_mask.unsqueeze(0)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def pad_binary_mask(values: list[int], max_length: int) -> torch.Tensor:
    """Pad 0/1 response mask without going through the tokenizer."""
    trimmed = values[:max_length]
    padded = trimmed + [0] * max(0, max_length - len(trimmed))
    return torch.tensor(padded, dtype=torch.long).unsqueeze(0)


def agent_output_to_field(
    output: AgentLoopOutput,
    tokenizer,
    prompt_length: int,
    response_length: int,
    sample_kwargs: dict[str, Any],
) -> dict[str, Any]:
    prompt_output = pad_token_ids(tokenizer, output.prompt_ids, max_length=prompt_length, padding_side="left")
    response_output = pad_token_ids(tokenizer, output.response_ids, max_length=response_length, padding_side="right")
    response_mask_tensor = pad_binary_mask(output.response_mask, max_length=response_length)

    response_logprobs = None
    if output.response_logprobs is not None:
        pad_size = response_length - len(output.response_logprobs)
        response_logprobs = torch.tensor(output.response_logprobs + [0.0] * pad_size).unsqueeze(0)

    response_mask = response_mask_tensor * response_output["attention_mask"]
    attention_mask = torch.cat([prompt_output["attention_mask"], response_output["attention_mask"]], dim=1)
    input_ids = torch.cat([prompt_output["input_ids"], response_output["input_ids"]], dim=1)
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids = position_ids.clamp(min=0)

    field = output.as_dict()
    field.update(sample_kwargs)
    field.pop("multi_modal_data", None)
    field.pop("rm_scores", None)
    field["prompts"] = prompt_output["input_ids"].squeeze(0)
    field["responses"] = response_output["input_ids"].squeeze(0)
    field["response_mask"] = response_mask.squeeze(0)
    field["loss_mask"] = field["response_mask"]
    field["input_ids"] = input_ids.squeeze(0)
    field["attention_mask"] = attention_mask.squeeze(0)
    field["position_ids"] = position_ids.squeeze(0)
    field["multi_modal_inputs"] = {}
    if response_logprobs is not None:
        field["rollout_log_probs"] = response_logprobs.squeeze(0)
    # Write outcome reward to last valid token of the response.
    if output.reward_score is not None:
        rm_scores = torch.zeros(response_length, dtype=torch.float32)
        valid_len = int(field["response_mask"].sum().item())
        if valid_len > 0:
            rm_scores[valid_len - 1] = float(output.reward_score)
        field["rm_scores"] = rm_scores
    extra = output.extra_fields if isinstance(output.extra_fields, dict) else {}
    # Present when score-time attach ran; omit otherwise so native GRPO is untouched.
    if extra.get("step_advantage") is not None:
        field["step_advantage"] = field["response_mask"].to(dtype=torch.float32) * float(extra["step_advantage"])
    # Traj identity for native group estimators (GRPO, RLOO, ...).
    if "session_id" in extra:
        field["session_id"] = torch.tensor(int(extra["session_id"]), dtype=torch.int64)
    # verl-agent Search: per-step action validity for invalid_action_penalty.
    is_valid = extra.get("is_action_valid", True)
    field["is_action_valid"] = torch.tensor(1.0 if bool(is_valid) else 0.0, dtype=torch.float32)
    return field


async def write_agent_outputs_to_tq(
    outputs: list[AgentLoopOutput],
    tokenizer,
    prompt_length: int,
    response_length: int,
    partition_id: str,
    prompt_uids: list[str] | None = None,
    global_steps: int | None = None,
) -> None:
    keys, fields, tags = [], [], []
    for output in outputs:
        extra = output.extra_fields
        uid = extra["uid"]
        session_id = extra["session_id"]
        index = extra.get("index", 0)
        policy_step = int(extra.get("sandgraph_policy_step", 0))
        sample_kwargs = {
            k: extra[k]
            for k in (
                "uid",
                "session_id",
                "global_steps",
                "validate",
                "index",
                "raw_prompt",
                "reward_model",
                "data_source",
            )
            if k in extra
        }
        field = agent_output_to_field(
            output,
            tokenizer=tokenizer,
            prompt_length=prompt_length,
            response_length=response_length,
            sample_kwargs=sample_kwargs,
        )
        if int(field["response_mask"].sum().item()) <= 0:
            continue
        key = f"{uid}_{session_id}_{index}_{policy_step}"
        if str(extra.get("sandgraph_segment_kind") or "policy") == "verify":
            key = f"{key}_verify"
        keys.append(key)
        fields.append(field)
        tags.append(
            {
                "global_steps": extra.get("global_steps"),
                "status": "success",
                "prompt_len": len(output.prompt_ids),
                "response_len": len(output.response_ids),
                "seq_len": len(output.prompt_ids) + len(output.response_ids),
            }
        )

    if fields:
        await tq.async_kv_batch_put(
            keys=keys,
            fields=list_of_dict_to_tensordict(fields),
            tags=tags,
            partition_id=partition_id,
        )

    if prompt_uids is None:
        finished_uids = {extra["uid"] for output in outputs for extra in [output.extra_fields]}
    else:
        finished_uids = {str(uid) for uid in prompt_uids}

    if global_steps is None:
        for output in outputs:
            extra = output.extra_fields
            if extra.get("global_steps") is not None:
                global_steps = extra.get("global_steps")
                break
    finished_tag: dict[str, Any] = {"status": "finished"}
    if global_steps is not None:
        finished_tag["global_steps"] = global_steps

    for uid in finished_uids:
        await tq.async_kv_put(key=uid, partition_id=partition_id, tag=finished_tag)

    return {key: dict(tag) for key, tag in zip(keys, tags, strict=True)}

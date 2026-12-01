# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import random

import numpy as np
import torch
import torch.distributed as dist
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.device import is_npu_available
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import (
    batch_effective_seqlens,
    batch_has_storage_padding,
    batch_storage_seqlens,
    nested_row_sums,
    rearrange_micro_batches,
    restore_dynamic_batch,
)
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding, response_to_nested

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_DYNAMIC_BSZ_DEBUG = os.environ.get("VERL_DYNAMIC_BSZ_DEBUG", "1") == "1"
_DYNAMIC_BSZ_DEBUG_ALL_MICROS = os.environ.get("VERL_DYNAMIC_BSZ_DEBUG_ALL_MICROS", "1") == "1"
_MICRO_BATCH_DEBUG = os.environ.get("VERL_MICRO_BATCH_DEBUG", "1") == "1"


def _should_log_micro_batches(dp_group, *, use_dynamic_bsz: bool) -> bool:
    if dp_group is not None and dist.is_initialized() and dist.get_rank(dp_group) != 0:
        return False
    if use_dynamic_bsz:
        return _DYNAMIC_BSZ_DEBUG
    return _MICRO_BATCH_DEBUG


def _micro_batch_seqlens(micro_batch: TensorDict) -> torch.Tensor:
    if "attention_mask" in micro_batch.keys() or "input_ids" in micro_batch.keys():
        return batch_effective_seqlens(micro_batch)
    return torch.zeros(len(micro_batch), dtype=torch.long)


def _effective_seqlens(micro_batch: TensorDict) -> torch.Tensor:
    """Prefer attention_mask (unpadded) over storage width."""
    if "attention_mask" in micro_batch.keys():
        return batch_effective_seqlens(micro_batch)
    if "response_mask" in micro_batch.keys():
        response_mask = micro_batch["response_mask"]
        if response_mask.is_nested:
            response_lens = nested_row_sums(response_mask)
        else:
            response_lens = response_mask.sum(dim=-1)
        if "prompts" in micro_batch.keys():
            prompts = micro_batch["prompts"]
            if prompts.is_nested:
                prompt_lens = prompts.offsets().diff()
            else:
                pad_token_id = micro_batch.get("pad_token_id", None)
                if pad_token_id is not None:
                    prompt_lens = (prompts != int(pad_token_id)).sum(dim=-1)
                else:
                    prompt_lens = prompts.ne(0).sum(dim=-1)
            return prompt_lens + response_lens
        return response_lens
    return _micro_batch_seqlens(micro_batch)


def micro_batch_token_stats(micro_batch: TensorDict) -> tuple[int, int, int, int]:
    """Return (n_samples, sum_tokens, max_seq, min_seq) for a micro-batch."""
    n_samples = len(micro_batch)
    if "input_ids" not in micro_batch and "response_mask" not in micro_batch.keys():
        return n_samples, 0, 0, 0
    seqlens = _effective_seqlens(micro_batch)
    return (
        n_samples,
        int(seqlens.sum().item()),
        int(seqlens.max().item()),
        int(seqlens.min().item()),
    )


def _batch_seqlens(data: TensorDict) -> torch.Tensor:
    return batch_effective_seqlens(data)


def _materialize_tensordict(data: TensorDict) -> TensorDict:
    """Eagerly materialize lazy TensorDict views (e.g. mini-batch slices)."""
    if getattr(data, "is_lazy", False):
        data = data.to_tensordict()
    return tu.contiguous(data)


def maybe_unpad_batch_for_dynamic_bsz(data: TensorDict) -> TensorDict:
    """Strip storage padding before dynamic-bsz packing and varlen forward."""
    data = _materialize_tensordict(data)

    if not batch_has_storage_padding(data):
        return data

    required = ("input_ids", "attention_mask", "response_mask", "position_ids")
    if not all(key in data.keys() for key in required):
        return data

    pad_token_id = tu.get_non_tensor_data(data, key="pad_token_id", default=0)
    pad_fields = {"input_ids", "prompts", "responses"}
    for key in list(data.keys()):
        val = data.get(key)
        if isinstance(val, torch.Tensor) and val.is_nested:
            pad = int(pad_token_id) if key in pad_fields else 0
            data[key] = torch.nested.to_padded_tensor(val, padding=pad)

    unpadded = left_right_2_no_padding(data)
    tu.assign_non_tensor(unpadded, pad_mode=DatasetPadMode.NO_PADDING)
    return unpadded


def extract_response_slices_for_tq(
    batch: TensorDict,
    *,
    slices: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Extract response-only nested tensors for TQ after worker forward.

    When TQ rows carry storage padding (effective seqlen < nested row width), worker
    ``maybe_unpad_batch_for_dynamic_bsz`` produces unpadded full-sequence log_probs,
    but ``response_mask`` in TQ still uses padded offsets.  ``response_from_nested``
    then mis-aligns slices.  This helper unpads layout fields, uses
    ``no_padding_2_padding`` (same as ray_trainer), then re-nests with the original
    TQ ``response_mask`` for storage.
    """
    batch = _materialize_tensordict(batch)
    response_mask = batch["response_mask"]

    if os.environ.get("VERL_PPO_LOGPROB_DEBUG", "0") == "1" and batch_has_storage_padding(batch):
        storage = batch_storage_seqlens(batch)
        effective = batch_effective_seqlens(batch)
        logger.info(
            "[PPO_LOGPROB] storage_padding batch=%d storage=[%d,%d] effective=[%d,%d]",
            len(batch),
            int(storage.min().item()),
            int(storage.max().item()),
            int(effective.min().item()),
            int(effective.max().item()),
        )

    aligned = maybe_unpad_batch_for_dynamic_bsz(batch)
    out: dict[str, torch.Tensor] = {}
    for name, tensor in slices.items():
        padded = no_padding_2_padding(tensor, aligned)
        out[name] = response_to_nested(padded.float(), response_mask)
    return out


def _should_log_micro_detail(micro_idx: int, num_micros: int) -> bool:
    if _DYNAMIC_BSZ_DEBUG_ALL_MICROS:
        return True
    if micro_idx in (0, 1):
        return True
    return micro_idx == num_micros - 1


def _should_log_fixed_micro_detail(micro_idx: int, num_micros: int) -> bool:
    if _MICRO_BATCH_DEBUG:
        return True
    return micro_idx < min(3, num_micros)


def log_dynamic_bsz_stats(
    data: TensorDict,
    micro_batches: list[TensorDict],
    *,
    use_dynamic_bsz: bool,
    max_token_len: int | None = None,
    dp_group=None,
):
    """Log per-micro-batch token stats to help debug dynamic batching / OOM."""
    if not _should_log_micro_batches(dp_group, use_dynamic_bsz=use_dynamic_bsz):
        return

    tag = tu.get_non_tensor_data(data=data, key="dynamic_bsz_tag", default="unknown")
    if "response_mask" in data.keys() or "prompts" in data.keys() or "attention_mask" in data.keys():
        batch_lens = torch.cat([_effective_seqlens(mb) for mb in micro_batches])
    else:
        batch_lens = _batch_seqlens(data)
    seqlens = batch_lens
    batch_n = len(seqlens)
    batch_total_tokens = int(seqlens.sum().item())
    batch_max_seq = int(seqlens.max().item())
    batch_min_seq = int(seqlens.min().item())

    micro_stats = [micro_batch_token_stats(mb) for mb in micro_batches]
    num_micros = len(micro_stats)
    micro_n = [s[0] for s in micro_stats]
    micro_tokens = [s[1] for s in micro_stats]
    micro_max_seq = [s[2] for s in micro_stats]

    if use_dynamic_bsz and max_token_len is not None and max_token_len > 0:
        micro_util = [100.0 * t / max_token_len for t in micro_tokens]
        avg_util = sum(micro_util) / num_micros if num_micros else 0.0
        cap_str = f"max_token_len={max_token_len} avg_cap_util={avg_util:.1f}%"
        log_prefix = "DYNAMIC_BSZ"
    else:
        micro_util = []
        micro_bsz = data.get("micro_batch_size_per_gpu")
        micro_bsz_str = f"micro_bsz_per_gpu={int(micro_bsz)}" if micro_bsz is not None else "fixed_bsz"
        cap_str = micro_bsz_str
        log_prefix = "MICRO_BATCH"

    rank = dist.get_rank() if dist.is_initialized() else 0
    dp_rank = dist.get_rank(dp_group) if dp_group is not None and dist.is_initialized() else rank

    logger.info(
        "[%s tag=%s rank=%d dp=%d mode=%s] "
        "batch: n=%d total_tokens=%d max_seq=%d min_seq=%d num_micro=%d %s",
        log_prefix,
        tag,
        rank,
        dp_rank,
        "dynamic" if use_dynamic_bsz else "fixed",
        batch_n,
        batch_total_tokens,
        batch_max_seq,
        batch_min_seq,
        num_micros,
        cap_str,
    )
    print(
        f"[{log_prefix} tag={tag} rank={rank} dp={dp_rank} mode={'dynamic' if use_dynamic_bsz else 'fixed'}] "
        f"batch: n={batch_n} total_tokens={batch_total_tokens} max_seq={batch_max_seq} "
        f"min_seq={batch_min_seq} num_micro={num_micros} {cap_str}",
        flush=True,
    )

    debug_all_micros = _DYNAMIC_BSZ_DEBUG_ALL_MICROS if use_dynamic_bsz else _MICRO_BATCH_DEBUG
    for micro_idx, (n, tokens, max_seq, min_seq) in enumerate(micro_stats):
        if use_dynamic_bsz:
            if not _should_log_micro_detail(micro_idx, num_micros):
                continue
        elif not _should_log_fixed_micro_detail(micro_idx, num_micros):
            continue
        util_str = f" cap_util={micro_util[micro_idx]:.1f}%" if micro_util else ""
        line = (
            f"  micro[{micro_idx}]: n={n} tokens={tokens} max_seq={max_seq} min_seq={min_seq}{util_str}"
        )
        logger.info("[%s tag=%s] %s", log_prefix, tag, line.strip())
        print(f"[{log_prefix} tag={tag}] {line}", flush=True)

    if num_micros > 3 and not debug_all_micros:
        omitted = num_micros - 3
        summary = (
            f"  ... ({omitted} micro-batches omitted; set "
            f"{'VERL_DYNAMIC_BSZ_DEBUG_ALL_MICROS' if use_dynamic_bsz else 'VERL_MICRO_BATCH_DEBUG'}=0 "
            f"to reduce verbosity) "
            f"micro_n={micro_n} micro_tokens={micro_tokens} micro_max_seq={micro_max_seq}"
        )
        logger.info("[%s tag=%s] %s", log_prefix, tag, summary.strip())
        print(f"[{log_prefix} tag={tag}] {summary}", flush=True)


def enable_full_determinism(seed: int):
    """
    Helper function for reproducibility in distributed training.
    See https://pytorch.org/docs/stable/notes/randomness.html for details.
    """

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    if is_npu_available:
        # The environment variable required to enable deterministic mode on Ascend NPUs.
        os.environ["HCCL_DETERMINISTIC"] = "true"
        os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    # Enable CUDNN deterministic mode
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    if is_npu_available:
        torch.npu.manual_seed(seed)
        torch.npu.manual_seed_all(seed)


def prepare_micro_batches(
    data: TensorDict,
    dp_group=None,
    num_batches_divided_by=None,
    same_micro_num_in_dp=True,
    min_num_micro_batch=None,
    use_dynamic_bsz_balance=True,
):
    """
    Prepare micro batches from data.
    """
    data = maybe_unpad_batch_for_dynamic_bsz(data)
    use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)
    sp_size = tu.get_non_tensor_data(data=data, key="sp_size", default=1)

    force_group_size = tu.get_non_tensor_data(data=data, key="force_group_size", default=1)

    max_token_len = None
    if use_dynamic_bsz:
        assert "max_token_len_per_gpu" in data.keys(), "max_token_len_per_gpu must be set when use_dynamic_bsz is True"
        max_token_len_per_gpu = data["max_token_len_per_gpu"]
        max_token_len = max_token_len_per_gpu * sp_size
        micro_batches, batch_idx_list = rearrange_micro_batches(
            data,
            max_token_len=max_token_len,
            dp_group=dp_group,
            num_batches_divided_by=num_batches_divided_by,
            same_micro_num_in_dp=same_micro_num_in_dp,
            min_num_micro_batch=min_num_micro_batch,
            use_dynamic_bsz_balance=use_dynamic_bsz_balance,
            force_group_size=force_group_size,
        )
    else:
        total_data_size = len(data)
        micro_batch_size_per_gpu = data["micro_batch_size_per_gpu"]
        assert total_data_size % (force_group_size * micro_batch_size_per_gpu) == 0, (
            "data size must be divisible by force_group_size * micro_batch_size_per_gpu"
        )
        micro_batches = tu.chunk_tensordict(data, total_data_size // (micro_batch_size_per_gpu * force_group_size))
        batch_idx_list = None

    log_dynamic_bsz_stats(
        data,
        micro_batches,
        use_dynamic_bsz=use_dynamic_bsz,
        max_token_len=max_token_len,
        dp_group=dp_group,
    )
    return micro_batches, batch_idx_list


def postprocess_batch_func(output_lst, indices, data: TensorDict):
    """postprocess the output of a forward_backward_batch.
    output_lst is a list of dict containing outputs for each micro-batch
    reorder entropy and outputs. Return None for other pp ranks
    only on last rank. It should be on every tp rank

    each losses_reduced contains 1. model_output, 2. loss, 3. metrics.
    """

    use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    assert pad_mode == DatasetPadMode.NO_PADDING, "postprocess_batch_func only support NO_PADDING pad_mode"

    # losses_reduced is a list of dict containing outputs for each micro-batch
    # reorder entropy and outputs. Return None for other pp ranks
    # only on last rank. It should be on every tp rank

    # losses_reduced contains 1. model_output, 2. loss, 3. metrics.
    # We perform reverse

    model_output = {}
    losses = []
    aggregated_metrics = {}

    # model output
    for o in output_lst:
        if "model_output" in o:
            for key, val in o["model_output"].items():
                if key not in model_output:
                    model_output[key] = []
                model_output[key].append(val)

    # concat results from micro batches
    for key, val in model_output.items():
        if pad_mode == DatasetPadMode.NO_PADDING:
            tensors = [tensor for nt in model_output[key] for tensor in nt.unbind()]
            model_output[key] = torch.nested.as_nested_tensor(tensors, layout=torch.jagged)
        else:
            raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        # reverse with dynamic bsz
        if use_dynamic_bsz:
            model_output[key] = restore_dynamic_batch(model_output[key], indices)

    # loss
    for o in output_lst:
        if "loss" in o:
            losses.append(o["loss"])

    # metrics
    for o in output_lst:
        if "metrics" in o:
            metrics = o["metrics"]
            append_to_dict(aggregated_metrics, metrics)

    output = {
        "model_output": model_output,
        "loss": losses,
        "metrics": aggregated_metrics,
    }

    return output

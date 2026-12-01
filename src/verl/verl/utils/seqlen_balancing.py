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

import copy
import heapq
from itertools import chain

import torch
from torch import distributed as dist

from verl.protocol import DataProto
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_name


def calculate_workload(seqlen_list: torch.Tensor) -> torch.Tensor:
    """Calculate approximate computational workload for transformer attention.

    Estimates FLOPs for dense transformer blocks based on sequence length using
    the formula: FLOPs ≈ 12 * hidden_size² * seqlen + 2 * hidden_size * seqlen²

    The constants are calibrated for a 7B model (hidden_size=4096), yielding:
    workload ∝ 24576 * seqlen + seqlen²

    Args:
        seqlen_list: Sequence lengths as a tensor.

    Returns:
        torch.Tensor: Estimated workload values proportional to actual FLOPs.

    Note:
        The returned values are relative workloads, not actual FLOP counts.
        Useful for balancing computation across data parallel ranks.
    """
    return 24576 * seqlen_list + seqlen_list**2


def karmarkar_karp(seqlen_list: list[int], k_partitions: int, equal_size: bool) -> list[list[int]]:
    """Partition items into k groups using the Karmarkar-Karp differencing method.

    Implements the Largest Differencing Method (LDM) algorithm for balanced
    multi-way number partitioning. This heuristic produces near-optimal partitions
    by iteratively combining the sets with the largest difference.

    Args:
        seqlen_list: Values to partition (typically sequence lengths or workloads).
        k_partitions: Number of partitions to create.
        equal_size: If True, each partition will have exactly len(seqlen_list) / k_partitions
            items. If False, partitions may have different sizes.

    Returns:
        list[list[int]]: List of k partitions, each containing indices into seqlen_list.

    See Also:
        https://en.wikipedia.org/wiki/Largest_differencing_method

    Note:
        When equal_size=True, len(seqlen_list) must be divisible by k_partitions.
    """

    # see: https://en.wikipedia.org/wiki/Largest_differencing_method
    class Set:
        def __init__(self) -> None:
            self.sum = 0
            self.items = []

        def add(self, idx: int, val: int):
            self.items.append((idx, val))
            self.sum += val

        def merge(self, other):
            for idx, val in other.items:
                self.items.append((idx, val))
                self.sum += val

        def __lt__(self, other):
            if self.sum != other.sum:
                return self.sum < other.sum
            if len(self.items) != len(other.items):
                return len(self.items) < len(other.items)
            return self.items < other.items

    class State:
        def __init__(self, items: list[tuple[int, int]], k: int) -> None:
            self.k = k
            # sets should always be decreasing order
            self.sets = [Set() for _ in range(k)]
            assert len(items) in [1, k], f"{len(items)} not in [1, {k}]"
            for i, (idx, seqlen) in enumerate(items):
                self.sets[i].add(idx=idx, val=seqlen)
            self.sets = sorted(self.sets, reverse=True)

        def get_partitions(self):
            partitions = []
            for i in range(len(self.sets)):
                cur_partition = []
                for idx, _ in self.sets[i].items:
                    cur_partition.append(idx)
                partitions.append(cur_partition)
            return partitions

        def merge(self, other):
            for i in range(self.k):
                self.sets[i].merge(other.sets[self.k - 1 - i])
            self.sets = sorted(self.sets, reverse=True)

        @property
        def spread(self) -> int:
            return self.sets[0].sum - self.sets[-1].sum

        def __lt__(self, other):
            # least heap, let the state with largest spread to be popped first,
            # if the spread is the same, let the state who has the largest set
            # to be popped first.
            if self.spread != other.spread:
                return self.spread > other.spread
            return self.sets[0] > other.sets[0]

        def __repr__(self) -> str:
            repr_str = "["
            for i in range(self.k):
                if i > 0:
                    repr_str += ","
                repr_str += "{"
                for j, (_, seqlen) in enumerate(self.sets[i].items):
                    if j > 0:
                        repr_str += ","
                    repr_str += str(seqlen)
                repr_str += "}"
            repr_str += "]"
            return repr_str

    sorted_seqlen_list = sorted([(seqlen, i) for i, seqlen in enumerate(seqlen_list)])
    states_pq = []
    if equal_size:
        assert len(seqlen_list) % k_partitions == 0, f"{len(seqlen_list)} % {k_partitions} != 0"
        for offset in range(0, len(sorted_seqlen_list), k_partitions):
            items = []
            for i in range(k_partitions):
                seqlen, idx = sorted_seqlen_list[offset + i]
                items.append((idx, seqlen))
            heapq.heappush(states_pq, State(items=items, k=k_partitions))
    else:
        for seqlen, idx in sorted_seqlen_list:
            heapq.heappush(states_pq, State(items=[(idx, seqlen)], k=k_partitions))

    while len(states_pq) > 1:
        state0 = heapq.heappop(states_pq)
        state1 = heapq.heappop(states_pq)
        # merge states
        state0.merge(state1)
        heapq.heappush(states_pq, state0)

    final_state = states_pq[0]
    partitions = final_state.get_partitions()
    if equal_size:
        for i, partition in enumerate(partitions):
            assert len(partition) * k_partitions == len(seqlen_list), (
                f"{len(partition)} * {k_partitions} != {len(seqlen_list)}"
            )
    return partitions


def greedy_partition(seqlen_list: list[int], k_partitions: int, equal_size: bool) -> list[list[int]]:
    """Partition items into k groups using a greedy assignment strategy.

    Assigns each item to the partition with the smallest current sum, iterating
    through items in order. Simpler but typically less optimal than Karmarkar-Karp.

    Args:
        seqlen_list: Values to partition (typically sequence lengths or workloads).
        k_partitions: Number of partitions to create.
        equal_size: If True, adds a bias to ensure equal partition sizes.
            Requires len(seqlen_list) to be divisible by k_partitions.

    Returns:
        list[list[int]]: List of k partitions, each containing indices into seqlen_list.

    Note:
        When equal_size=True, a large bias is added to encourage equal distribution
        of items before considering the actual values.
    """
    bias = sum(seqlen_list) + 1 if equal_size else 0
    sorted_seqlen = [(seqlen + bias, i) for i, seqlen in enumerate(seqlen_list)]
    partitions = [[] for _ in range(k_partitions)]
    partition_sums = [0 for _ in range(k_partitions)]
    for seqlen, i in sorted_seqlen:
        min_idx = None
        for j in range(k_partitions):
            if min_idx is None or partition_sums[j] < partition_sums[min_idx]:
                min_idx = j
        partitions[min_idx].append(i)
        partition_sums[min_idx] += seqlen
    if equal_size:
        for i, partition in enumerate(partitions):
            assert len(partition) * k_partitions == len(seqlen_list), (
                f"{len(partition)} * {k_partitions} != {len(seqlen_list)}"
            )
    return partitions


def get_seqlen_balanced_partitions(seqlen_list: list[int], k_partitions: int, equal_size: bool):
    """
    Calculates partitions of indices from seqlen_list such that the sum of sequence lengths
    in each partition is balanced. Uses the Karmarkar-Karp differencing method.

    This is useful for balancing workload across devices or batches, especially when
    dealing with variable sequence lengths.

    Args:
        seqlen_list (List[int]): A list of sequence lengths for each item.
        k_partitions (int): The desired number of partitions.
        equal_size (bool): If True, ensures that each partition has the same number of items.
                           Requires len(seqlen_list) to be divisible by k_partitions.
                           If False, partitions can have varying numbers of items, focusing
                           only on balancing the sum of sequence lengths.

    Returns:
        List[List[int]]: A list containing k_partitions lists. Each inner list contains the
                         original indices of the items assigned to that partition. The indices
                         within each partition list are sorted.

    Raises:
        AssertionError: If len(seqlen_list) < k_partitions.
        AssertionError: If equal_size is True and len(seqlen_list) is not divisible by k_partitions.
        AssertionError: If any resulting partition is empty.
    """
    assert len(seqlen_list) >= k_partitions, f"number of items:[{len(seqlen_list)}] < k_partitions:[{k_partitions}]"

    def _check_and_sort_partitions(partitions):
        assert len(partitions) == k_partitions, f"{len(partitions)} != {k_partitions}"
        seen_idx = set()
        sorted_partitions = [None] * k_partitions
        for i, partition in enumerate(partitions):
            assert len(partition) > 0, f"the {i}-th partition is empty"
            for idx in partition:
                seen_idx.add(idx)
            sorted_partitions[i] = sorted(partition)
        assert seen_idx == set(range(len(seqlen_list)))
        return sorted_partitions

    partitions = karmarkar_karp(seqlen_list=seqlen_list, k_partitions=k_partitions, equal_size=equal_size)
    return _check_and_sort_partitions(partitions)


def log_seqlen_unbalance(seqlen_list: list[int], partitions: list[list[int]], prefix):
    """
    Calculate and log metrics related to sequence length imbalance before and after partitioning.

    Args:
        seqlen_list (List[int]): A list of sequence lengths for each item.
        partitions (List[List[int]]): A list of partitions, where each inner list contains indices
                                      from seqlen_list assigned to that partition.
        prefix (str): A prefix to be added to each metric key in the returned dictionary.

    Returns:
        dict: A dictionary containing metrics related to sequence length imbalance.
    """
    # Get the number of partitions
    k_partition = len(partitions)
    # assert len(seqlen_list) % k_partition == 0
    batch_size = len(seqlen_list) // k_partition
    min_sum_seqlen = None
    max_sum_seqlen = None
    total_sum_seqlen = 0

    # Iterate over each batch of sequence lengths
    for offset in range(0, len(seqlen_list), batch_size):
        cur_sum_seqlen = sum(seqlen_list[offset : offset + batch_size])
        if min_sum_seqlen is None or cur_sum_seqlen < min_sum_seqlen:
            min_sum_seqlen = cur_sum_seqlen
        if max_sum_seqlen is None or cur_sum_seqlen > max_sum_seqlen:
            max_sum_seqlen = cur_sum_seqlen
        total_sum_seqlen += cur_sum_seqlen

    balanced_sum_seqlen_list = []
    for partition in partitions:
        cur_sum_seqlen_balanced = sum([seqlen_list[i] for i in partition])
        balanced_sum_seqlen_list.append(cur_sum_seqlen_balanced)
    # print("balanced_sum_seqlen_list: ", balanced_sum_seqlen_list)
    min_sum_seqlen_balanced = min(balanced_sum_seqlen_list)
    max_sum_seqlen_balanced = max(balanced_sum_seqlen_list)

    return {
        f"{prefix}/min": min_sum_seqlen,
        f"{prefix}/max": max_sum_seqlen,
        f"{prefix}/minmax_diff": max_sum_seqlen - min_sum_seqlen,
        f"{prefix}/balanced_min": min_sum_seqlen_balanced,
        f"{prefix}/balanced_max": max_sum_seqlen_balanced,
        f"{prefix}/mean": total_sum_seqlen / len(partitions),
    }


def _micro_batch_token_sum(partition: list[int], seqlen_list: list[int]) -> int:
    return sum(seqlen_list[i] for i in partition)


def _partition_groups(partition: list[int], force_group_size: int) -> list[list[int]]:
    if force_group_size == 1:
        return [[idx] for idx in partition]
    sorted_part = sorted(partition)
    groups = [sorted_part[i : i + force_group_size] for i in range(0, len(sorted_part), force_group_size)]
    assert all(len(group) == force_group_size for group in groups), (
        f"partition {partition} is not aligned to force_group_size={force_group_size}"
    )
    return groups


def _pack_micro_batches_by_token_cap(
    seqlen_list: list[int],
    max_token_len: int,
    force_group_size: int = 1,
) -> list[list[int]]:
    """Pack samples into micro-batches with sum(seqlen) <= max_token_len per bin."""
    batch_size = len(seqlen_list)
    assert batch_size % force_group_size == 0, (
        f"batch size {batch_size} must be divisible by force_group_size {force_group_size}"
    )

    groups: list[tuple[int, list[int]]] = []
    for group_idx in range(batch_size // force_group_size):
        start = group_idx * force_group_size
        indices = list(range(start, start + force_group_size))
        tokens = _micro_batch_token_sum(indices, seqlen_list)
        assert tokens <= max_token_len, (
            f"group token sum {tokens} exceeds max_token_len {max_token_len} "
            f"(force_group_size={force_group_size}, indices={indices})"
        )
        groups.append((tokens, indices))

    groups.sort(key=lambda item: item[0], reverse=True)

    bins: list[tuple[int, list[int]]] = []
    for tokens, indices in groups:
        best_idx = None
        best_remaining = None
        for bin_idx, (bin_sum, _) in enumerate(bins):
            if bin_sum + tokens <= max_token_len:
                remaining = max_token_len - (bin_sum + tokens)
                if best_remaining is None or remaining < best_remaining:
                    best_idx = bin_idx
                    best_remaining = remaining
        if best_idx is None:
            bins.append((tokens, indices[:]))
        else:
            bin_sum, bin_indices = bins[best_idx]
            bins[best_idx] = (bin_sum + tokens, bin_indices + indices)

    return [indices for _, indices in bins]


def _split_partition_by_groups(
    partition: list[int],
    seqlen_list: list[int],
    max_token_len: int,
    force_group_size: int,
) -> tuple[list[int], list[int]]:
    """Split one micro-batch into two non-empty parts, each within max_token_len."""
    groups = _partition_groups(partition, force_group_size)
    if len(groups) < 2:
        raise ValueError(
            f"cannot split partition with {len(groups)} group(s) "
            f"(force_group_size={force_group_size})"
        )

    part_a_groups = groups[:]
    part_b_groups: list[list[int]] = []
    running_b = 0
    while len(part_a_groups) > 1:
        group = part_a_groups.pop()
        group_tokens = _micro_batch_token_sum(group, seqlen_list)
        if running_b + group_tokens <= max_token_len:
            part_b_groups.insert(0, group)
            running_b += group_tokens
        else:
            part_a_groups.append(group)
            break

    if not part_b_groups:
        group = part_a_groups.pop()
        part_b_groups = [group]

    part_a = [idx for group in part_a_groups for idx in group]
    part_b = [idx for group in part_b_groups for idx in group]
    assert part_a and part_b
    assert _micro_batch_token_sum(part_a, seqlen_list) <= max_token_len
    assert _micro_batch_token_sum(part_b, seqlen_list) <= max_token_len
    return part_a, part_b


def _ensure_micro_batch_count(
    partitions: list[list[int]],
    seqlen_list: list[int],
    target_count: int,
    max_token_len: int,
    force_group_size: int,
) -> list[list[int]]:
    """Increase micro-batch count by splitting the largest splittable partitions."""
    partitions = [partition[:] for partition in partitions]
    while len(partitions) < target_count:
        splittable = [
            idx
            for idx, partition in enumerate(partitions)
            if len(partition) >= 2 * force_group_size
        ]
        if not splittable:
            raise ValueError(
                f"cannot create {target_count} micro-batches without exceeding max_token_len="
                f"{max_token_len}; stuck at {len(partitions)} "
                f"(force_group_size={force_group_size})"
            )
        split_idx = max(
            splittable,
            key=lambda idx: _micro_batch_token_sum(partitions[idx], seqlen_list),
        )
        part_a, part_b = _split_partition_by_groups(
            partitions[split_idx],
            seqlen_list,
            max_token_len,
            force_group_size,
        )
        partitions[split_idx] = part_a
        partitions.append(part_b)
    return partitions


def _validate_micro_batch_token_cap(
    partitions: list[list[int]],
    seqlen_list: list[int],
    max_token_len: int,
) -> None:
    for micro_idx, partition in enumerate(partitions):
        token_sum = _micro_batch_token_sum(partition, seqlen_list)
        assert token_sum <= max_token_len, (
            f"micro-batch {micro_idx} token sum {token_sum} exceeds max_token_len {max_token_len} "
            f"(indices={partition})"
        )


def ceildiv(a: int, b: int) -> int:
    """Compute ceiling division of a by b.

    Returns the smallest integer greater than or equal to a/b.
    Uses the identity: ceil(a/b) = floor((a + b - 1) / b) = -(-a // b)

    Args:
        a: Dividend (numerator).
        b: Divisor (denominator), must be non-zero.

    Returns:
        int: Ceiling of a divided by b.

    Example:
        >>> ceildiv(7, 3)  # ceil(7/3) = ceil(2.33) = 3
        3
        >>> ceildiv(6, 3)  # ceil(6/3) = ceil(2.0) = 2
        2
    """
    return -(a // -b)


def nested_row_sums(tensor: torch.Tensor) -> torch.Tensor:
    """Per-row sum for nested (jagged) or dense tensors."""
    if not tensor.is_nested:
        return tensor.sum(dim=-1).long()
    parts = tensor.unbind()
    if len(parts) == 0:
        return torch.zeros(0, dtype=torch.long, device=tensor.device)
    return torch.stack([part.sum() for part in parts]).long()


def batch_storage_seqlens(batch) -> torch.Tensor:
    """Physical row width per sample (includes padding slots in nested TQ batches)."""
    input_ids = batch["input_ids"]
    if input_ids.is_nested:
        return input_ids.offsets().diff().long()
    return torch.full(
        (input_ids.shape[0],),
        input_ids.shape[1],
        dtype=torch.long,
        device=input_ids.device,
    )


def batch_effective_seqlens(batch) -> torch.Tensor:
    """Per-sample effective token count after removing padding, shape (batch_size,)."""
    if "attention_mask" in batch.keys():
        return nested_row_sums(batch["attention_mask"])
    if "response_mask" in batch.keys() and "prompts" in batch.keys():
        response_mask = batch["response_mask"]
        response_lens = nested_row_sums(response_mask) if response_mask.is_nested else response_mask.sum(dim=-1).long()
        prompts = batch["prompts"]
        if prompts.is_nested:
            prompt_lens = prompts.offsets().diff()
        else:
            pad_token_id = batch.get("pad_token_id", None)
            if pad_token_id is not None:
                prompt_lens = (prompts != int(pad_token_id)).sum(dim=-1).long()
            else:
                prompt_lens = prompts.ne(0).sum(dim=-1).long()
        return prompt_lens + response_lens
    input_ids = batch["input_ids"]
    if input_ids.is_nested:
        return input_ids.offsets().diff().long()
    raise KeyError("batch_effective_seqlens requires attention_mask or input_ids")


def batch_has_storage_padding(batch) -> bool:
    """True when stored tensor rows are wider than the effective (unpadded) sequence."""
    if "attention_mask" not in batch.keys() or "input_ids" not in batch.keys():
        return False
    storage = batch_storage_seqlens(batch)
    effective = batch_effective_seqlens(batch)
    return bool((storage > effective).any().item())


def roundup_divisible(a: int, b: int) -> int:
    """Round up a to the nearest multiple of b.

    Returns the smallest multiple of b that is >= a.

    Args:
        a: Value to round up.
        b: Divisor to round to (must be positive).

    Returns:
        int: Smallest multiple of b that is >= a.

    Example:
        >>> roundup_divisible(7, 4)  # nearest multiple of 4 >= 7 is 8
        8
        >>> roundup_divisible(8, 4)  # 8 is already a multiple of 4
        8
    """
    return ((a + b - 1) // b) * b


def rearrange_micro_batches(
    batch,
    max_token_len,
    dp_group=None,
    num_batches_divided_by=None,
    same_micro_num_in_dp=True,
    min_num_micro_batch=None,
    use_dynamic_bsz_balance=True,
    force_group_size=1,
):
    """
    Split a batch into micro-batches by total token count, with optional DP sync and padding.

    Each returned micro-batch satisfies sum(effective_seqlen) <= max_token_len. When
    min_num_micro_batch / DP sync / virtual-PP alignment require more micro-batches than
    the natural token-cap packing, the largest splittable micro-batches are subdivided
    while preserving the token cap.

    Args:
        batch (TensorDict): must include "attention_mask" (B*S); other fields are sliced similarly.
        max_token_len (int): max sum of attention_mask per micro-batch.
        dp_group (optional): torch.distributed group for data-parallel sync.
        num_batches_divided_by (optional): virtual pipeline parallel size, for megatron.
        same_micro_num_in_dp (bool): if True and dp_group set, pad all ranks to the same count.
        min_num_micro_batch (int, optional): force at least this many splits (pads empty ones).
        use_dynamic_bsz_balance (bool, optional): reorder micro-batches for pipeline bubbles.
        force_group_size (int, optional): force consecutive samples to be in the same micro-batch (for RM training).

    Returns:
        List[TensorDict]: the micro-batches.
        List[List[int]]: index lists mapping each micro-batch back to original positions.
    """
    # Per-sample effective length (unpadded). Prefer attention_mask over storage width
    # so TQ / AgentLoop fixed-width nested rows pack by real tokens, not pad slots.
    seq_len_effective: torch.Tensor = batch_effective_seqlens(batch)
    max_seq_len = int(seq_len_effective.max().item())

    assert max_token_len >= max_seq_len, (
        f"max_token_len must be greater than the sequence length. Got {max_token_len=} and {max_seq_len=}"
    )

    # Validate force_group_size
    batch_size = len(seq_len_effective)
    assert batch_size % force_group_size == 0, (
        f"Batch size {batch_size} must be divisible by force_group_size {force_group_size}"
    )

    seqlen_list = [int(x) for x in seq_len_effective.tolist()]

    micro_bsz_idx = _pack_micro_batches_by_token_cap(
        seqlen_list=seqlen_list,
        max_token_len=max_token_len,
        force_group_size=force_group_size,
    )

    num_micro_batches = len(micro_bsz_idx)
    if min_num_micro_batch is not None:
        num_micro_batches = max(min_num_micro_batch, num_micro_batches)
    if dist.is_initialized() and same_micro_num_in_dp and dp_group is not None:
        num_micro_batches_tensor = torch.tensor([num_micro_batches], device=get_device_name())
        dist.all_reduce(num_micro_batches_tensor, op=dist.ReduceOp.MAX, group=dp_group)
        num_micro_batches = int(num_micro_batches_tensor.cpu().item())
    if num_batches_divided_by is not None:
        num_micro_batches = roundup_divisible(num_micro_batches, num_batches_divided_by)

    if num_micro_batches > len(micro_bsz_idx):
        micro_bsz_idx = _ensure_micro_batch_count(
            micro_bsz_idx,
            seqlen_list,
            num_micro_batches,
            max_token_len,
            force_group_size,
        )

    _validate_micro_batch_token_cap(micro_bsz_idx, seqlen_list, max_token_len)

    if use_dynamic_bsz_balance:
        micro_bsz_idx.sort(
            key=lambda partition: (
                _micro_batch_token_sum(partition, seqlen_list),
                partition[0] if partition else 0,
            ),
            reverse=True,
        )
        # Place smaller micro-batches at both ends to reduce pipeline warm-up/cool-down bubbles.
        micro_bsz_idx = micro_bsz_idx[::2][::-1] + micro_bsz_idx[1::2]

    micro_batches = []

    for partition in micro_bsz_idx:
        curr_micro_batch = tu.index_select_tensor_dict(batch, partition)
        micro_batches.append(curr_micro_batch)

    return micro_batches, micro_bsz_idx


def get_reverse_idx(idx_map):
    """
    Build the inverse of an index mapping.

    Args:
        idx_map (Sequence[int]): Sequence where idx_map[i] = j.

    Returns:
        List[int]: Inverse mapping list such that output[j] = i for each i.
    """
    reverse_idx_map = copy.deepcopy(idx_map)

    for i, idx in enumerate(idx_map):
        reverse_idx_map[idx] = i

    return reverse_idx_map


def prepare_dynamic_batch(
    data: DataProto,
    max_token_len: int,
    dp_group=None,
    num_batches_divided_by=None,
    same_micro_num_in_dp=True,
    min_num_micro_batch=None,
    use_dynamic_bsz_balance=True,
) -> tuple[list[DataProto], list[list[int]]]:
    """
    Prepare a batch for dynamic batching.

    Args:
        data (DataProto): The input data.
        max_token_len (int): The maximum token length for dynamic batching.

    Returns:
        Tuple[List[DataProto], List[List[int]]]: A tuple containing a list of DataProto objects
        and a list of index lists.
    """
    batch, batch_idx_list = rearrange_micro_batches(
        data.batch,
        max_token_len=max_token_len,
        dp_group=dp_group,
        num_batches_divided_by=num_batches_divided_by,
        same_micro_num_in_dp=same_micro_num_in_dp,
        min_num_micro_batch=min_num_micro_batch,
        use_dynamic_bsz_balance=use_dynamic_bsz_balance,
    )
    micro_batches = []
    for i, batch_idx in enumerate(batch_idx_list):
        tensors = dict(batch[i])
        non_tensors = {key: value[batch_idx] for key, value in data.non_tensor_batch.items()}
        meta_info = copy.deepcopy(data.meta_info)
        micro_batches.append(DataProto.from_dict(tensors, non_tensors, meta_info=meta_info))

    return micro_batches, batch_idx_list


def restore_dynamic_batch(data: torch.Tensor, batch_idx_list: list[list[int]]) -> torch.Tensor:
    """
    Restore a batch from dynamic batching.

    Args:
        data (torch.Tensor): The input data.
        batch_idx_list (List[List[int]]): The list of index lists.

    Returns:
        torch.Tensor: The restored data.
    """
    indices = list(chain.from_iterable(batch_idx_list))
    batch_size = data.shape[0]
    assert len(indices) == batch_size, f"{len(indices)} vs. {batch_size}"
    revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)

    if data.is_nested:
        data_lst = data.unbind()
        tensors = [data_lst[i] for i in revert_indices]
        reverted_data = torch.nested.as_nested_tensor(tensors, layout=torch.jagged)
    else:
        reverted_data = data[revert_indices]

    return reverted_data


def get_group_balanced_partitions(
    seqlen_list: list[int],
    uid_list: list,
    k_partitions: int,
) -> list[list[int]]:
    """
    Partition samples into k groups while keeping samples with the same uid together.

    Args:
        seqlen_list: List of sequence lengths for each sample.
        uid_list: List of uids identifying which samples share the same prefix.
                  Samples with the same uid will be kept together.
        k_partitions: Number of partitions (typically world_size).

    Returns:
        List of k lists, each containing sample indices assigned to that partition.
        Samples with the same uid are guaranteed to be in the same partition.
    """
    assert len(seqlen_list) == len(uid_list), "seqlen_list and uid_list must have same length"

    # Build groups: each group contains indices of samples with the same uid
    # Assumes samples with same uid are contiguous
    groups = []  # List of (group_indices, group_total_seqlen)
    current_uid = None
    current_indices = []
    current_seqlen = 0

    for i, (seqlen, uid) in enumerate(zip(seqlen_list, uid_list, strict=False)):
        if uid != current_uid:
            if current_indices:
                groups.append((current_indices, current_seqlen))
            current_uid = uid
            current_indices = [i]
            current_seqlen = seqlen
        else:
            current_indices.append(i)
            current_seqlen += seqlen

    # Don't forget the last group
    if current_indices:
        groups.append((current_indices, current_seqlen))

    num_groups = len(groups)
    assert num_groups >= k_partitions, (
        f"Number of uid groups ({num_groups}) must be >= k_partitions ({k_partitions}). "
        f"Consider reducing world_size or increasing batch_size."
    )

    # Calculate workload for each group (as integers for partitioning)
    group_workloads = []
    for indices, total_seqlen in groups:
        # Use sum of individual workloads for more accurate estimation
        workload = sum(int(calculate_workload(torch.tensor([seqlen_list[i]])).item()) for i in indices)
        group_workloads.append(workload)

    # Use Karmarkar-Karp to partition groups
    # equal_size=True ensures each partition gets the same number of groups,
    # which is required when each group has the same number of samples (rollout.n)
    group_partitions = get_seqlen_balanced_partitions(
        seqlen_list=group_workloads,
        k_partitions=k_partitions,
        equal_size=True,
    )

    # Convert group partitions to sample partitions
    sample_partitions = []
    for group_partition in group_partitions:
        sample_indices = []
        for group_idx in group_partition:
            sample_indices.extend(groups[group_idx][0])
        sample_partitions.append(sorted(sample_indices))

    return sample_partitions

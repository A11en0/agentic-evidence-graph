import torch
from tensordict import TensorDict

from verl.utils.seqlen_balancing import (
    _ensure_micro_batch_count,
    _micro_batch_token_sum,
    _pack_micro_batches_by_token_cap,
    batch_effective_seqlens,
    rearrange_micro_batches,
)


def _assert_partitions_respect_cap(partitions, seqlen_list, max_token_len):
    seen = set()
    for partition in partitions:
        token_sum = _micro_batch_token_sum(partition, seqlen_list)
        assert token_sum <= max_token_len, f"{token_sum=} > {max_token_len=}, partition={partition}"
        seen.update(partition)
    assert seen == set(range(len(seqlen_list)))


def test_pack_respects_token_cap():
    seqlen_list = [3000, 2500, 2000, 1500, 1000, 500, 400, 300]
    max_token_len = 4000
    partitions = _pack_micro_batches_by_token_cap(seqlen_list, max_token_len)
    _assert_partitions_respect_cap(partitions, seqlen_list, max_token_len)
    assert len(partitions) >= 3


def test_pack_worst_case_old_logic_would_violate_cap():
    # Workload balancing into 1 bin would exceed token cap; packing must split long seqs.
    seqlen_list = [3500, 3500, 500, 500]
    max_token_len = 4000
    partitions = _pack_micro_batches_by_token_cap(seqlen_list, max_token_len)
    _assert_partitions_respect_cap(partitions, seqlen_list, max_token_len)
    assert len(partitions) == 2
    assert all(_micro_batch_token_sum(partition, seqlen_list) == 4000 for partition in partitions)


def test_force_group_size_keeps_groups_intact():
    seqlen_list = [1000, 1000, 1500, 1500, 500, 500]
    max_token_len = 4000
    partitions = _pack_micro_batches_by_token_cap(seqlen_list, max_token_len, force_group_size=2)
    _assert_partitions_respect_cap(partitions, seqlen_list, max_token_len)
    for partition in partitions:
        assert len(partition) % 2 == 0
        for start in range(0, len(partition), 2):
            pair = sorted(partition[start : start + 2])
            assert pair[1] - pair[0] == 1


def test_ensure_min_count_splits_without_violating_cap():
    seqlen_list = [2000, 2000, 2000, 2000]
    max_token_len = 4000
    partitions = _pack_micro_batches_by_token_cap(seqlen_list, max_token_len)
    assert len(partitions) == 2
    expanded = _ensure_micro_batch_count(partitions, seqlen_list, 4, max_token_len, force_group_size=1)
    assert len(expanded) == 4
    _assert_partitions_respect_cap(expanded, seqlen_list, max_token_len)


def test_rearrange_micro_batches_end_to_end():
    seqlen_list = [2800, 2600, 2400, 2200, 800, 600, 400, 200]
    attention_mask = torch.zeros(len(seqlen_list), 3000, dtype=torch.long)
    for row, seqlen in enumerate(seqlen_list):
        attention_mask[row, -seqlen:] = 1
    batch = TensorDict(
        {
            "input_ids": torch.zeros(len(seqlen_list), 3000, dtype=torch.long),
            "attention_mask": attention_mask,
        },
        batch_size=[len(seqlen_list)],
    )
    max_token_len = 4000
    micro_batches, micro_idx = rearrange_micro_batches(
        batch,
        max_token_len=max_token_len,
        use_dynamic_bsz_balance=False,
    )
    assert len(micro_batches) == len(micro_idx)
    for partition in micro_idx:
        assert _micro_batch_token_sum(partition, seqlen_list) <= max_token_len
    _assert_partitions_respect_cap(micro_idx, seqlen_list, max_token_len)


def _left_padded_mask(seqlen: int, width: int) -> torch.Tensor:
    mask = torch.zeros(width, dtype=torch.long)
    mask[width - seqlen :] = 1
    return mask


def test_rearrange_nested_padded_rows_use_attention_mask():
    """TQ stores fixed-width nested rows; packing must use mask sums, not row width."""
    seqlen_list = [2000, 1800, 1500, 1200]
    storage_width = 6200
    mask_rows = [_left_padded_mask(s, storage_width) for s in seqlen_list]
    id_rows = [torch.zeros(storage_width, dtype=torch.long) for _ in seqlen_list]
    batch = TensorDict(
        {
            "input_ids": torch.nested.as_nested_tensor(id_rows, layout=torch.jagged),
            "attention_mask": torch.nested.as_nested_tensor(mask_rows, layout=torch.jagged),
        },
        batch_size=[len(seqlen_list)],
    )
    assert batch_effective_seqlens(batch).tolist() == seqlen_list
    max_token_len = 4000
    _, micro_idx = rearrange_micro_batches(
        batch,
        max_token_len=max_token_len,
        use_dynamic_bsz_balance=False,
    )
    _assert_partitions_respect_cap(micro_idx, seqlen_list, max_token_len)
    assert len(micro_idx) == 2
    token_sums = sorted(_micro_batch_token_sum(p, seqlen_list) for p in micro_idx)
    assert token_sums == [2700, 3800]

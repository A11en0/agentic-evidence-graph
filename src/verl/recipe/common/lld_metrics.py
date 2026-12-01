# Copyright (c) SandGraph contributors.
"""LLD diagnostics: mean / sum token log-prob of correct vs incorrect trajectories.

Tracks Lazy Likelihood Displacement (Deng et al. 2025 / Search-R1 collapse paper):
reward may rise while ``log π(correct)`` stagnates or falls. Call after
``old_log_probs`` is available (policy that generated / recomputed the batch).

Metrics (when ``acc`` is present)::

    actor/logp_correct_mean          # length-normalized mean token logπ, then mean over trajs
    actor/logp_incorrect_mean
    actor/logp_all_mean
    actor/logp_correct_sum           # Σ logπ over masked tokens (paper-style), then mean over trajs
    actor/logp_incorrect_sum
    actor/logp_all_sum
    actor/logp_correct_n
    actor/logp_incorrect_n
    actor/logp_correct_vs_ref_mean   # only if ref_log_prob given
    actor/logp_incorrect_vs_ref_mean
    actor/logp_correct_vs_ref_sum
    actor/logp_incorrect_vs_ref_sum
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch


def _as_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def sequence_mean_logp(log_probs: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Per-row length-normalized mean log-prob over response tokens. Shape ``[B]``."""
    mask = response_mask.to(dtype=log_probs.dtype)
    denom = mask.sum(dim=-1).clamp(min=1.0)
    return (log_probs * mask).sum(dim=-1) / denom


def sequence_sum_logp(log_probs: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Per-row sum log-prob over masked response tokens (paper sequence LL). Shape ``[B]``."""
    mask = response_mask.to(dtype=log_probs.dtype)
    return (log_probs * mask).sum(dim=-1)


def extract_acc_from_extra_fields(extra_fields: list[Any] | tuple[Any, ...] | np.ndarray) -> np.ndarray:
    """Pull ``reward_extra_info['acc']`` (EM) from TQ ``extra_fields`` rows. NaN if missing."""
    out = np.full(len(extra_fields), np.nan, dtype=np.float64)
    for i, extra in enumerate(extra_fields):
        if not isinstance(extra, dict):
            continue
        reward_extra = extra.get("reward_extra_info") or {}
        if not isinstance(reward_extra, dict):
            continue
        acc = _as_float(reward_extra.get("acc"))
        if acc is None:
            acc = _as_float(reward_extra.get("em"))
        if acc is not None:
            out[i] = acc
    return out


def _uid_aggregate(
    logp: torch.Tensor,
    lengths: torch.Tensor,
    acc: np.ndarray,
    uids: np.ndarray | list[Any] | None,
    *,
    mode: Literal["mean", "sum"] = "mean",
) -> tuple[torch.Tensor, np.ndarray]:
    """Collapse multi-segment rows that share a uid.

    ``mean``: length-weighted mean of per-row mean logp (= global token mean).
    ``sum``: plain sum of per-row sum logp (= global token sum; paper-style).
    ``acc`` = max over rows of that uid.
    """
    if uids is None:
        return logp, acc
    uid_list = [str(u) for u in uids]
    if len(uid_list) != int(logp.shape[0]):
        return logp, acc

    buckets: dict[str, list[int]] = {}
    for i, uid in enumerate(uid_list):
        buckets.setdefault(uid, []).append(i)

    agg_logp: list[torch.Tensor] = []
    agg_acc: list[float] = []
    for idxs in buckets.values():
        idx_t = torch.tensor(idxs, device=logp.device, dtype=torch.long)
        if mode == "sum":
            agg_logp.append(logp[idx_t].sum())
        else:
            w = lengths[idx_t].clamp(min=1.0)
            agg_logp.append((logp[idx_t] * w).sum() / w.sum())
        row_acc = acc[idxs]
        valid = row_acc[~np.isnan(row_acc)]
        agg_acc.append(float(np.max(valid)) if valid.size else float("nan"))
    return torch.stack(agg_logp), np.asarray(agg_acc, dtype=np.float64)


def compute_lld_logp_metrics(
    *,
    old_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    acc: np.ndarray | torch.Tensor | list[Any] | None,
    ref_log_prob: torch.Tensor | None = None,
    uids: np.ndarray | list[Any] | None = None,
    correct_threshold: float = 0.999,
) -> dict[str, float]:
    """Aggregate mean / sum logπ for correct / incorrect rows (or uid-collapsed trajectories)."""
    if old_log_probs is None or response_mask is None:
        return {}
    if acc is None:
        return {}

    if isinstance(acc, torch.Tensor):
        acc_np = acc.detach().float().cpu().numpy().astype(np.float64)
    else:
        acc_np = np.asarray([_as_float(x) if _as_float(x) is not None else np.nan for x in acc], dtype=np.float64)

    if acc_np.shape[0] != int(old_log_probs.shape[0]):
        return {}

    lengths = response_mask.to(dtype=torch.float32).sum(dim=-1)
    logp_mean = sequence_mean_logp(old_log_probs.float(), response_mask)
    logp_sum = sequence_sum_logp(old_log_probs.float(), response_mask)
    # Keep a copy of row-level acc for optional vs-ref path before uid collapse.
    acc_rows = acc_np.copy()
    logp_mean, acc_mean = _uid_aggregate(logp_mean, lengths, acc_np, uids, mode="mean")
    logp_sum, acc_sum = _uid_aggregate(logp_sum, lengths, acc_rows, uids, mode="sum")
    # correct/incorrect split must share the same uid collapse; mean/sum use identical acc.
    assert acc_mean.shape == acc_sum.shape
    acc_np = acc_mean

    # Historical names: ``*_mean`` = token-averaged; ``*_sum`` = sequence Σ (paper).
    metrics: dict[str, float] = {
        "actor/logp_all_mean": float(logp_mean.mean().detach().item()),
        "actor/logp_all_sum": float(logp_sum.mean().detach().item()),
    }

    known = ~np.isnan(acc_np)
    if not bool(known.any()):
        return metrics

    correct = known & (acc_np >= correct_threshold)
    incorrect = known & (acc_np < correct_threshold)
    metrics["actor/logp_correct_n"] = float(correct.sum())
    metrics["actor/logp_incorrect_n"] = float(incorrect.sum())

    corr_t = torch.as_tensor(correct, device=logp_mean.device)
    incorr_t = torch.as_tensor(incorrect, device=logp_mean.device)

    if correct.any():
        metrics["actor/logp_correct_mean"] = float(logp_mean[corr_t].mean().item())
        metrics["actor/logp_correct_sum"] = float(logp_sum[corr_t].mean().item())
    else:
        metrics["actor/logp_correct_mean"] = float("nan")
        metrics["actor/logp_correct_sum"] = float("nan")

    if incorrect.any():
        metrics["actor/logp_incorrect_mean"] = float(logp_mean[incorr_t].mean().item())
        metrics["actor/logp_incorrect_sum"] = float(logp_sum[incorr_t].mean().item())
    else:
        metrics["actor/logp_incorrect_mean"] = float("nan")
        metrics["actor/logp_incorrect_sum"] = float("nan")

    if ref_log_prob is not None and ref_log_prob.shape == old_log_probs.shape:
        delta_mean = sequence_mean_logp(old_log_probs.float() - ref_log_prob.float(), response_mask)
        delta_sum = sequence_sum_logp(old_log_probs.float() - ref_log_prob.float(), response_mask)
        lengths = response_mask.to(dtype=delta_mean.dtype).sum(dim=-1)
        if uids is not None:
            if isinstance(acc, torch.Tensor):
                acc_vs = acc.detach().float().cpu().numpy().astype(np.float64)
            else:
                acc_vs = np.asarray(
                    [_as_float(x) if _as_float(x) is not None else np.nan for x in acc], dtype=np.float64
                )
            acc_vs_rows = acc_vs.copy()
            delta_mean, acc_delta = _uid_aggregate(delta_mean, lengths, acc_vs, uids, mode="mean")
            delta_sum, _ = _uid_aggregate(delta_sum, lengths, acc_vs_rows, uids, mode="sum")
        else:
            acc_delta = acc_np
        known_d = ~np.isnan(acc_delta)
        correct_d = known_d & (acc_delta >= correct_threshold)
        incorrect_d = known_d & (acc_delta < correct_threshold)
        if correct_d.any():
            c_t = torch.as_tensor(correct_d, device=delta_mean.device)
            metrics["actor/logp_correct_vs_ref_mean"] = float(delta_mean[c_t].mean().item())
            metrics["actor/logp_correct_vs_ref_sum"] = float(delta_sum[c_t].mean().item())
        if incorrect_d.any():
            i_t = torch.as_tensor(incorrect_d, device=delta_mean.device)
            metrics["actor/logp_incorrect_vs_ref_mean"] = float(delta_mean[i_t].mean().item())
            metrics["actor/logp_incorrect_vs_ref_sum"] = float(delta_sum[i_t].mean().item())

    return metrics

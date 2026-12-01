# Copyright (c) SandGraph contributors.
"""SandGraph GiGPO / GPGPO step advantages (r_t → R_t → Ã).

    r_t = outcome                     on answer (always)
    r_t += α · φ_inc                  on expand when ``include_process_reward``
    r_t −= invalid_coef               on invalid steps when *not* include_process (gigpo)
    R_t = Σ_{k≥t} γ^{k-t} r_k
    Ã_t = zscore_{scope|uid}(R_t)      without outcome gating
    Ã_t = z(R_outcome) + gate·z(R_φ)  with outcome gating

``gigpo`` → outcome-only + Ã-side invalid (aligns verl-agent dual-write);
``gpgpo`` → + process φ; Ã skips invalid (A_grpo still gets trainer penalty).
Buckets follow ``step_advantage_scope`` (``info`` | ``anchor``).
Episode GRPO stays in the trainer: ``A = A_grpo + λ · Ã``.

Only ``step_advantage`` is written onto segments (needed by TQ).
"""

from __future__ import annotations

import hashlib
import uuid
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput

from recipe.sandgraph.config import get_sandgraph_config


# ---------------------------------------------------------------------------
# φ
# ---------------------------------------------------------------------------


def phi_of_passages(
    hashes: list[str],
    *,
    emb_by_hash: dict[str, np.ndarray],
    anchor_embs: list[np.ndarray],
    tau: float | None = None,
    hinge: bool | None = None,
) -> float:
    """Σ_h f(max_a cos(emb(h), emb(a)) - τ) over passage hashes."""
    if not hashes:
        return 0.0
    cfg = get_sandgraph_config()
    center = float(cfg.phi_tau if tau is None else tau)
    use_hinge = cfg.phi_hinge if hinge is None else bool(hinge)
    total = 0.0
    for h in hashes:
        emb = emb_by_hash[h]
        s = max(float(np.dot(emb, a)) for a in anchor_embs) if anchor_embs else 0.0
        score = s - center
        total += max(0.0, score) if use_hinge else score
    if getattr(cfg, "phi_mean_pool", False) and len(hashes) > 0:
        return float(total / len(hashes))
    return float(total)


# ---------------------------------------------------------------------------
# History walk / PPR ids
# ---------------------------------------------------------------------------


def _new_hashes(env: Any, entry: dict[str, Any]) -> list[str]:
    return [env._stable_id_to_hash[str(pid)] for pid in entry["result"]["new_passage_ids"]]


def _advance(history: list[dict[str, Any]], hi: int, tool: str) -> tuple[int, dict[str, Any]]:
    """Next non-passive history row with ``tool`` (skips other tools and passive)."""
    found = next(
        j
        for j in range(hi, len(history))
        if not history[j].get("passive") and history[j]["tool"] == tool
    )
    return found + 1, history[found]


def _ppr_top_k_ids(ppr_hashes: list[str] | None) -> list[str]:
    top_k = max(1, int(get_sandgraph_config().ppr_k))
    ids: list[str] = []
    for h in ppr_hashes or []:
        if h and h not in ids:
            ids.append(h)
        if len(ids) >= top_k:
            break
    return ids


# ---------------------------------------------------------------------------
# GiGPO bucket keys
# ---------------------------------------------------------------------------


def compute_ppr_anchor_keys_by_policy_step(extra_fields: dict[str, Any]) -> dict[int, str]:
    """GiGPO key = frozenset of obs PPR top-k ``passage_hash`` ids per policy step."""
    keys: dict[int, str] = {}
    for state in sorted(extra_fields["sandgraph_state_steps"], key=lambda s: int(s["step"])):
        ids = _ppr_top_k_ids(state.get("ppr_anchor_content_ids"))
        keys[int(state["step"])] = "G:" + "|".join(sorted(ids)) if ids else "G:"
    return keys


def compute_info_anchor_keys_by_policy_step(
    extra_fields: dict[str, Any],
    env: Any,
) -> dict[int, str]:
    """Sticky retrieval-info fingerprint (passage_hash sets) per policy step."""
    question = str(extra_fields["sandgraph_question"])
    states = sorted(extra_fields["sandgraph_state_steps"], key=lambda s: int(s["step"]))
    history = env._tool_call_history
    hi = 0

    info_key = "Q:" + hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]

    keys: dict[int, str] = {}
    for state in states:
        ps = int(state["step"])
        keys[ps] = info_key
        for tool_result in state["tool_results"]:
            if tool_result["tool"] != "expand":
                continue
            # ``_advance`` skips prune/verify/passive; only expand moves the info key.
            try:
                hi, entry = _advance(history, hi, "expand")
            except StopIteration:
                active_h = [str(x) for x in (state.get("active_passage_hashes") or []) if str(x)]
                if active_h:
                    info_key = "I:" + "|".join(sorted(active_h))
                continue
            new_hashes = _new_hashes(env, entry)
            outcome = str(entry["result"].get("retrieval_outcome") or "")
            skipped = (
                tool_result.get("skipped_final_turn") or tool_result.get("search_skipped_final_turn")
                or entry["result"].get("skipped_final_turn") or entry["result"].get("search_skipped_final_turn")
            )
            if not skipped and tool_result.get("ok", True) and outcome != "duplicate" and new_hashes:
                info_key = "I:" + "|".join(sorted(new_hashes))
    return keys


# ---------------------------------------------------------------------------
# IGPO-style Working-Graph Potential Φ(G_t) and ΔΦ(G_t)
# ---------------------------------------------------------------------------


def _extract_gt_candidates(extra_fields: dict[str, Any]) -> list[str]:
    """Extract ground-truth answer strings from ``reward_model`` or ``sandgraph_extra_info``."""
    candidates: list[str] = []

    def _collect(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, str):
            for part in val.split("<|answer_split|>"):
                s = part.strip()
                if s and s not in candidates:
                    candidates.append(s)
        elif isinstance(val, dict):
            for k in ("target", "ground_truth", "answer", "answers", "label"):
                if k in val:
                    _collect(val[k])
        elif isinstance(val, (list, tuple, set, np.ndarray)):
            for item in val:
                _collect(item)

    _collect(extra_fields.get("reward_model"))
    if not candidates:
        _collect(extra_fields.get("sandgraph_extra_info"))
    return candidates


def _extract_gold_evidence(extra_fields: dict[str, Any]) -> list[str]:
    """Extract multi-hop gold supporting evidence passages from ``sandgraph_extra_info['evidence']``."""
    extra_info = extra_fields.get("sandgraph_extra_info")
    if not isinstance(extra_info, dict):
        return []
    raw_ev = extra_info.get("evidence")
    if raw_ev is None:
        return []
    if isinstance(raw_ev, str):
        s = raw_ev.strip()
        return [s] if s else []
    if isinstance(raw_ev, (list, tuple, set, np.ndarray)):
        return [str(x).strip() for x in raw_ev if str(x).strip()]
    return []


def _passage_gt_coverage(passage_text: str, gt_candidates: list[str]) -> float:
    """Coverage of ground-truth answer in ``passage_text`` in [0.0, 1.0].

    Returns 1.0 if any normalized GT candidate is a substring/token-sequence match
    (``subem_check``), else 0.5 * max token-level recall across GT candidates.
    """
    if not passage_text or not passage_text.strip() or not gt_candidates:
        return 0.0
    from src.eval.metrics.search_r1_em import normalize_answer, subem_check

    if float(subem_check(passage_text, gt_candidates)) >= 1.0:
        return 1.0
    p_tokens = set(normalize_answer(passage_text).split())
    if not p_tokens:
        return 0.0
    best_recall = 0.0
    for gt in gt_candidates:
        gt_tokens = normalize_answer(gt).split()
        if not gt_tokens:
            continue
        hit = sum(1 for tok in gt_tokens if tok in p_tokens)
        recall = float(hit) / float(len(gt_tokens))
        if recall > best_recall:
            best_recall = recall
    return 0.5 * best_recall


def _question_embedding_from_env(env: Any) -> np.ndarray | None:
    """Return normalized question embedding e(q_0) from ``env`` if available."""
    q_key = getattr(env, "_question_ner_key", None) or getattr(env, "_active_query_ner_key", None)
    q_store = getattr(env, "_query_ner_by_query", None) or {}
    seed = q_store.get(q_key) if q_key is not None else None
    if seed is None and q_store:
        seed = next(iter(q_store.values()))
    if seed is None:
        return None
    q_emb = getattr(seed, "query_embedding", None)
    if q_emb is None:
        return None
    arr = np.asarray(q_emb, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-8 else None


def compute_graph_potential(
    hashes: list[str],
    anchor_hashes: list[str] | None,
    *,
    env: Any,
    gt_candidates: list[str],
    gold_evidence: list[str] | None = None,
) -> float:
    """Compute working-graph state potential Φ(G_t) over active passage ``hashes``.

    Combines:
      1. Multi-hop gold evidence recall + answer coverage + PPR top-k rank concentration:
         ``0.85 * Φ_ev(H_t) + 0.15 * Φ_ev(A_t)``
      2. Anchor / question semantic alignment (signed, NO hinge):
         ``mean_{h in A_t} (cos(e_h, e_{q_0}) - τ)``
      3. Active distractor bloat penalty (excluding any hop-level gold or answer-bearing passage):
         ``-η * |{h in H_t : not is_gold(h)}|``
    """
    if not hashes:
        return 0.0
    from src.eval.metrics.retrieval_metrics import (
        evidence_contained_in_passage,
        sample_retrieval_recall,
        sample_retrieval_recall_soft,
    )

    cfg = get_sandgraph_config()
    text_by_hash = getattr(env, "hash_id_to_text", {}) or {}
    emb_by_hash = getattr(env, "_passage_emb_by_hash", {}) or {}
    ev_list = [e for e in (gold_evidence or []) if e]

    cov_by_hash = {
        h: _passage_gt_coverage(str(text_by_hash.get(h, "")), gt_candidates)
        for h in hashes
    }
    top_k = max(1, int(cfg.ppr_k))
    eff_anchors = [h for h in (anchor_hashes or []) if h in cov_by_hash][:top_k]
    if not eff_anchors:
        eff_anchors = list(hashes[:top_k])

    def _subset_ev_potential(subset_hashes: list[str]) -> float:
        if not subset_hashes:
            return 0.0
        ans_cov = max((cov_by_hash.get(h, 0.0) for h in subset_hashes), default=0.0)
        if not ev_list:
            return ans_cov
        passages = [str(text_by_hash.get(h, "")) for h in subset_hashes if text_by_hash.get(h)]
        if not passages:
            return ans_cov
        ev_hard = float(sample_retrieval_recall(passages, ev_list))
        ev_soft = float(sample_retrieval_recall_soft(passages, ev_list))
        ev_cov = 0.80 * ev_hard + 0.20 * ev_soft
        return 0.70 * ev_cov + 0.30 * ans_cov

    phi_gt = 0.85 * _subset_ev_potential(hashes) + 0.15 * _subset_ev_potential(eff_anchors)

    q_emb = _question_embedding_from_env(env)
    tau = float(cfg.phi_tau)
    anc_scores: list[float] = []
    for h in eff_anchors:
        emb = emb_by_hash.get(h)
        if emb is not None and q_emb is not None and emb.shape == q_emb.shape:
            emb_norm = float(np.linalg.norm(emb))
            sim = float(np.dot(emb, q_emb) / emb_norm) if emb_norm > 1e-8 else 0.0
        else:
            sim = tau
        anc_scores.append(sim - tau)
    phi_anc = float(sum(anc_scores) / len(anc_scores)) if anc_scores else 0.0

    def _is_gold_hash(h: str) -> bool:
        if cov_by_hash.get(h, 0.0) >= 1.0:
            return True
        if ev_list:
            p_text = str(text_by_hash.get(h, ""))
            if p_text and any(evidence_contained_in_passage(ev, p_text) for ev in ev_list):
                return True
        return False

    n_non_gold = sum(1 for h in hashes if not _is_gold_hash(h))
    return (
        float(cfg.ig_gt_beta) * phi_gt
        + float(cfg.ig_anchor_beta) * phi_anc
        - float(cfg.ig_bloat_penalty) * float(n_non_gold)
    )


def _reconstruct_step_graph_transitions(
    states: list[dict[str, Any]],
    extra_fields: dict[str, Any],
    env: Any,
) -> dict[int, tuple[list[str], list[str], list[str], list[str]]]:
    """Return ``{policy_step: (hashes_before, anchors_before, hashes_after, anchors_after)}``."""
    history = list(getattr(env, "_tool_call_history", []) or [])
    stable_to_hash = getattr(env, "_stable_id_to_hash", {}) or {}

    # Replay tool history to get exact active hashes before/after each non-passive step.
    replay_before: list[list[str]] = []
    replay_after: list[list[str]] = []
    active: list[str] = []
    i = 0
    n_hist = len(history)
    while i < n_hist:
        # Passive prunes before a policy turn's tool execution belong to the state observed at this turn.
        while i < n_hist and history[i].get("passive"):
            entry = history[i]
            if entry.get("tool") == "prune" and (entry.get("result") or {}).get("ok"):
                rem = {
                    stable_to_hash[str(pid)]
                    for pid in (entry["result"].get("removed_passage_ids") or [])
                    if str(pid) in stable_to_hash
                }
                active = [h for h in active if h not in rem]
            i += 1
        if i >= n_hist:
            break
        entry = history[i]
        before_snapshot = list(active)
        tool = entry.get("tool")
        res = entry.get("result") or {}
        if tool == "expand" and res.get("ok") and not (
            res.get("skipped_final_turn") or res.get("search_skipped_final_turn")
        ):
            prune_res = res.get("prune_result") or {}
            if prune_res.get("ok"):
                rem = {
                    stable_to_hash[str(pid)]
                    for pid in (prune_res.get("removed_passage_ids") or [])
                    if str(pid) in stable_to_hash
                }
                active = [h for h in active if h not in rem]
            for pid in res.get("new_passage_ids") or []:
                h = stable_to_hash.get(str(pid))
                if h and h not in active:
                    active.append(h)
        elif tool == "prune" and res.get("ok"):
            rem = {
                stable_to_hash[str(pid)]
                for pid in (res.get("removed_passage_ids") or [])
                if str(pid) in stable_to_hash
            }
            active = [h for h in active if h not in rem]
        i += 1
        # Include any passive prunes triggered immediately after this turn when fitting the next prompt.
        j = i
        post_active = list(active)
        while j < n_hist and history[j].get("passive"):
            p_entry = history[j]
            if p_entry.get("tool") == "prune" and (p_entry.get("result") or {}).get("ok"):
                rem = {
                    stable_to_hash[str(pid)]
                    for pid in (p_entry["result"].get("removed_passage_ids") or [])
                    if str(pid) in stable_to_hash
                }
                post_active = [h for h in post_active if h not in rem]
            j += 1
        replay_before.append(before_snapshot)
        replay_after.append(post_active)

    transitions: dict[int, tuple[list[str], list[str], list[str], list[str]]] = {}
    n_states = len(states)
    for idx, state in enumerate(states):
        ps = int(state["step"])
        anchors_before = _ppr_top_k_ids(state.get("ppr_anchor_content_ids"))
        if state.get("active_passage_hashes") is not None:
            h_before = [str(x) for x in state["active_passage_hashes"] if str(x)]
        elif idx < len(replay_before):
            h_before = list(replay_before[idx])
        else:
            h_before = []

        tools = [tr.get("tool") for tr in (state.get("tool_results") or [])]
        if idx + 1 < n_states:
            next_state = states[idx + 1]
            anchors_after = _ppr_top_k_ids(next_state.get("ppr_anchor_content_ids"))
            if next_state.get("active_passage_hashes") is not None:
                h_after = [str(x) for x in next_state["active_passage_hashes"] if str(x)]
            elif idx < len(replay_after):
                h_after = list(replay_after[idx])
            else:
                h_after = list(h_before)
        else:
            if "answer" in tools:
                h_after = list(h_before)
                anchors_after = list(anchors_before)
            else:
                final_hashes = extra_fields.get("final_active_passage_hashes")
                if final_hashes is not None:
                    h_after = [str(x) for x in final_hashes if str(x)]
                elif idx < len(replay_after):
                    h_after = list(replay_after[idx])
                else:
                    h_after = list(getattr(env, "passage_hashes", []) or h_before)
                anchors_after = list(h_after[: max(1, int(get_sandgraph_config().ppr_k))])
        transitions[ps] = (h_before, anchors_before, h_after, anchors_after)
    return transitions


# ---------------------------------------------------------------------------
# Immediate rewards → discounted return → group z-score
# ---------------------------------------------------------------------------


def compute_immediate_rewards_by_policy_step(
    extra_fields: dict[str, Any],
    outcome_score: float,
    *,
    env: Any,
    include_process: bool = True,
    apply_outcome_gate: bool = True,
    group_max_em: float | None = None,
) -> dict[int, float]:
    """r_t = α·φ_inc (expand) + outcome (answer). invalid_coef only when not include_process."""
    cfg = get_sandgraph_config()
    terminal = float(outcome_score)
    # gigpo (no process): mirror verl-agent Ã-side invalid; gpgpo skips (A_grpo handles it).
    inv_coef = 0.0 if include_process else float(cfg.invalid_action_penalty_coef)
    alpha = float(cfg.phi_alpha) if include_process else 0.0
    if include_process and apply_outcome_gate:
        alpha *= _process_outcome_gate(extra_fields, terminal, group_max_em=group_max_em)
    states = sorted(extra_fields["sandgraph_state_steps"], key=lambda s: int(s["step"]))
    history = env._tool_call_history
    baseline: set[str] = set()
    hi = 0

    imm: dict[int, float] = {}
    answer_steps: list[int] = []
    mode = str(getattr(cfg, "step_reward_mode", "incremental_phi") or "incremental_phi").strip().lower()
    if include_process and mode in ("gt_potential_ig", "logprob_ig"):
        transitions = _reconstruct_step_graph_transitions(states, extra_fields, env)
        gt_candidates = _extract_gt_candidates(extra_fields)
        gold_evidence = _extract_gold_evidence(extra_fields)
        logprob_gains = extra_fields.get("sandgraph_logprob_gains") or {}
        text_by_hash = getattr(env, "hash_id_to_text", {}) or {}
        for state in states:
            ps = int(state["step"])
            tools = [tr["tool"] for tr in state["tool_results"]]
            if "answer" in tools:
                answer_steps.append(ps)
                imm[ps] = 0.0
                continue
            if not state["assistant"]["is_action_valid"]:
                imm[ps] = -alpha * max(float(cfg.ig_noop_penalty), float(cfg.invalid_action_penalty_coef) * 0.1)
                continue
            h_before, anc_before, h_after, anc_after = transitions[ps]
            phi_before = compute_graph_potential(
                h_before, anc_before, env=env, gt_candidates=gt_candidates, gold_evidence=gold_evidence,
            )
            phi_after = compute_graph_potential(
                h_after, anc_after, env=env, gt_candidates=gt_candidates, gold_evidence=gold_evidence,
            )
            delta_phi = phi_after - phi_before
            has_lp = ps in logprob_gains or str(ps) in logprob_gains
            if mode == "logprob_ig" and has_lp:
                raw_lg = float(logprob_gains.get(ps, logprob_gains.get(str(ps), 0.0)))
                if ("expand" in tools or "prune" in tools) and h_after == h_before:
                    step_val = -float(cfg.ig_noop_penalty)
                else:
                    step_val = (raw_lg - float(cfg.ig_bloat_penalty)) + 0.2 * delta_phi
            else:
                if "expand" in tools or "prune" in tools:
                    if h_after == h_before:
                        step_val = -float(cfg.ig_noop_penalty)
                    else:
                        step_val = delta_phi
                elif "verify" in tools:
                    status = (
                        str(state["tool_results"][0].get("status") or "").strip().lower()
                        if state["tool_results"]
                        else ""
                    )
                    has_gold = any(
                        _passage_gt_coverage(str(text_by_hash.get(h, "")), gt_candidates) >= 1.0
                        for h in h_before
                    )
                    if not h_before:
                        step_val = -float(cfg.ig_noop_penalty)
                    elif (status == "sufficient" and has_gold) or (status == "insufficient" and not has_gold):
                        step_val = 0.05
                    else:
                        step_val = -float(cfg.ig_noop_penalty)
                else:
                    step_val = delta_phi
            imm[ps] = alpha * float(step_val)
    else:
        for state in states:
            ps = int(state["step"])
            tools = [tr["tool"] for tr in state["tool_results"]]
            r = 0.0
            if include_process:
                anchor_ids = _ppr_top_k_ids(state.get("ppr_anchor_content_ids"))
                anchor_embs = [env._passage_emb_by_hash[h] for h in anchor_ids]
                for tool_result in state["tool_results"]:
                    if tool_result["tool"] != "expand":
                        continue
                    # Always advance past this expand (incl. ok=False) so hi stays aligned.
                    hi, entry = _advance(history, hi, "expand")
                    if (
                        not tool_result.get("ok", True)
                        or tool_result.get("skipped_final_turn") or tool_result.get("search_skipped_final_turn")
                        or entry["result"].get("skipped_final_turn") or entry["result"].get("search_skipped_final_turn")
                    ):
                        continue
                    new_hashes = _new_hashes(env, entry)
                    incremental = [h for h in new_hashes if h not in baseline]
                    r += alpha * phi_of_passages(
                        incremental,
                        emb_by_hash={h: env._passage_emb_by_hash[h] for h in incremental},
                        anchor_embs=anchor_embs,
                    )
                    baseline.update(new_hashes)
            if "answer" in tools:
                answer_steps.append(ps)
            if inv_coef and not state["assistant"]["is_action_valid"]:
                r -= inv_coef
            imm[ps] = r

    if answer_steps:
        for ps in answer_steps:
            imm[ps] += terminal
    elif imm:
        imm[max(imm)] += terminal
    return imm


def _process_outcome_gate(
    extra_fields: dict[str, Any],
    outcome_score: float,
    *,
    group_max_em: float | None = None,
) -> float:
    if not get_sandgraph_config().phi_outcome_gate:
        return 1.0
    em = float((extra_fields.get("reward_extra_info") or {}).get("em", outcome_score))
    if em >= 1.0:
        return 1.0
    if group_max_em is not None and group_max_em >= 1.0:
        return 0.0
    return 0.2


def _build_step_group(anchor_keys: list[str], uids: list[str]) -> list[str]:
    """Cluster identical anchor keys within each uid; assign a UUID per cluster."""
    step_group_uids = [""] * len(anchor_keys)
    by_uid: dict[str, list[int]] = defaultdict(list)
    for i, uid in enumerate(uids):
        by_uid[uid].append(i)
    for indices in by_uid.values():
        clusters: dict[str, list[int]] = defaultdict(list)
        for i in indices:
            clusters[anchor_keys[i]].append(i)
        for members in clusters.values():
            gid = str(uuid.uuid4())
            for i in members:
                step_group_uids[i] = gid
    return step_group_uids


def _step_norm_reward(
    step_rewards: torch.Tensor,
    group_ids: list[str],
    *,
    traj_ids: list[int] | None = None,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Z-score normalize step returns within each step-group across distinct trajectories."""
    scores = step_rewards.clone()
    id2score: dict[str, list[torch.Tensor]] = defaultdict(list)
    id2trajs: dict[str, set[int]] = defaultdict(set)
    id2mean: dict[str, torch.Tensor] = {}
    id2std: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for i in range(scores.shape[0]):
            gid = group_ids[i]
            id2score[gid].append(scores[i])
            if traj_ids is not None:
                id2trajs[gid].add(int(traj_ids[i]))
        for gid, vals in id2score.items():
            stacked = torch.stack(vals)
            id2mean[gid] = stacked.mean()
            if len(vals) == 1 or (traj_ids is not None and len(id2trajs[gid]) < 2):
                id2std[gid] = torch.tensor(0.0)
            else:
                id2std[gid] = stacked.std()
        for i in range(scores.shape[0]):
            gid = group_ids[i]
            std_val = float(id2std[gid].item())
            if std_val <= epsilon:
                scores[i] = 0.0
            else:
                scores[i] = (scores[i] - id2mean[gid]) / (id2std[gid] + epsilon)
        return scores


def calculate_gigpo_step_advantages_for_prompt_group(
    trajectory_segment_groups: list[list[AgentLoopOutput]],
    envs: list[Any],
    include_process_reward: bool = False,
) -> None:
    """Attach GiGPO Ã onto all policy-turn segments of one prompt ``uid`` group.

    ``envs`` is parallel to ``trajectory_segment_groups`` (live ``LocalGraphEnv``
    per traj). Process φ is read from env.
    """
    cfg = get_sandgraph_config()
    gamma = float(cfg.gigpo_gamma)
    scope = cfg.step_advantage_scope
    mode = str(getattr(cfg, "step_reward_mode", "incremental_phi") or "incremental_phi").strip().lower()
    use_igpo_norm_first = include_process_reward and (
        bool(getattr(cfg, "igpo_norm_first", False)) or mode in ("gt_potential_ig", "logprob_ig")
    )

    flat_returns: list[float] = []
    flat_process_returns: list[float] = []
    flat_outcome_returns: list[float] = []
    flat_process_gates: list[float] = []
    separate_process = include_process_reward and cfg.phi_outcome_gate
    flat_keys: list[str] = []
    flat_uids: list[str] = []
    owners: list[tuple[int, int]] = []
    imm_by_traj: list[dict[int, float]] = []
    returns_by_traj: list[dict[int, float]] = []
    keys_by_traj: list[dict[int, str]] = []
    proc_imm_by_traj: list[dict[int, float]] = []
    tools_by_traj: list[dict[int, list[str]]] = []
    policy_steps_by_traj: list[list[int]] = []
    outcomes_by_traj: list[float] = []
    ems_by_traj: list[float] = []
    uids_by_traj: list[str] = []

    max_em_by_uid: dict[str, float] = defaultdict(float)
    for segs in trajectory_segment_groups:
        ex = segs[0].extra_fields
        u = str(ex["uid"])
        em_val = float((ex.get("reward_extra_info") or {}).get("em", 0.0))
        if em_val > max_em_by_uid[u]:
            max_em_by_uid[u] = em_val

    for traj_i, (segs, env) in enumerate(zip(trajectory_segment_groups, envs, strict=True)):
        extra = segs[0].extra_fields
        uid = str(extra["uid"])
        group_max_em = max_em_by_uid[uid]
        em_val = float((extra.get("reward_extra_info") or {}).get("em", 0.0))
        outcome = float(extra["reward_extra_info"]["answer_reward"]) - float(
            extra["reward_extra_info"].get("turn_penalty", 0.0)
        )
        policy_steps = [int(s["step"]) for s in extra["sandgraph_state_steps"]]
        tools_by_step = {
            int(s["step"]): [tr.get("tool") for tr in (s.get("tool_results") or [])]
            for s in extra["sandgraph_state_steps"]
        }

        step_rewards = compute_immediate_rewards_by_policy_step(
            extra,
            outcome_score=outcome,
            env=env,
            include_process=include_process_reward,
            apply_outcome_gate=(not use_igpo_norm_first),
            group_max_em=group_max_em,
        )
        process_rewards = (
            compute_immediate_rewards_by_policy_step(
                extra, outcome_score=0.0, env=env,
                include_process=True, apply_outcome_gate=False,
                group_max_em=group_max_em,
            )
            if (separate_process or use_igpo_norm_first) else {}
        )
        process_gate = (
            _process_outcome_gate(extra, outcome, group_max_em=group_max_em)
            if separate_process
            else 1.0
        )
        if scope == "anchor":
            anchor_keys = compute_ppr_anchor_keys_by_policy_step(extra)
        else:
            anchor_keys = compute_info_anchor_keys_by_policy_step(extra, env)

        running_return = 0.0
        process_return = 0.0
        outcome_return = 0.0
        step_returns: dict[int, float] = {}
        process_returns: dict[int, float] = {}
        outcome_returns: dict[int, float] = {}
        for idx, ps in enumerate(reversed(policy_steps)):
            # Only discount across expanding steps that consume a retrieval hop;
            # non-expanding maintenance steps (<prune>, <verify>) inherit downstream return undiscounted.
            is_expand = "expand" in tools_by_step.get(ps, [])
            step_discount = (gamma if is_expand else 1.0) if idx > 0 else 0.0
            running_return = float(step_rewards[ps]) + step_discount * running_return
            step_returns[ps] = running_return
            if separate_process:
                process_return = process_rewards[ps] + step_discount * process_return
                outcome_return = (step_rewards[ps] - process_gate * process_rewards[ps]) + step_discount * outcome_return
                process_returns[ps] = process_return
                outcome_returns[ps] = outcome_return

        imm_by_traj.append(step_rewards)
        returns_by_traj.append(step_returns)
        keys_by_traj.append(anchor_keys)
        proc_imm_by_traj.append(process_rewards)
        tools_by_traj.append(tools_by_step)
        policy_steps_by_traj.append(policy_steps)
        outcomes_by_traj.append(outcome)
        ems_by_traj.append(em_val)
        uids_by_traj.append(uid)

        for ps in policy_steps:
            flat_returns.append(step_returns[ps])
            flat_keys.append(anchor_keys[ps])
            flat_uids.append(uid)
            owners.append((traj_i, ps))
            if separate_process:
                flat_process_returns.append(process_returns[ps])
                flat_outcome_returns.append(outcome_returns[ps])
                flat_process_gates.append(process_gate)

    adv_by_traj: list[dict[int, float]] = [{} for _ in trajectory_segment_groups]
    if use_igpo_norm_first:
        # IGPO Normalize-First, Propagate-Second:
        # 1. Z-score normalize immediate process step rewards across all non-answer steps per uid.
        # 2. Z-score normalize terminal outcome rewards across trajectories per uid.
        # 3. Propagate backward (discounting ONLY positive terminal advantages so failed trajectories
        #    cannot procrastinate to dilute penalties), re-normalize cumulative process returns to
        #    unit variance per uid, and combine with bounded weight λ_ig.
        epsilon = 1e-6
        proc_vals_by_uid: dict[str, list[float]] = defaultdict(list)
        out_vals_by_uid: dict[str, list[float]] = defaultdict(list)
        for traj_i, uid in enumerate(uids_by_traj):
            out_vals_by_uid[uid].append(float(outcomes_by_traj[traj_i]))
            for ps in policy_steps_by_traj[traj_i]:
                if "answer" not in tools_by_traj[traj_i].get(ps, []):
                    proc_vals_by_uid[uid].append(float(proc_imm_by_traj[traj_i].get(ps, 0.0)))

        proc_stats: dict[str, tuple[float, float]] = {}
        for uid, vals in proc_vals_by_uid.items():
            if len(vals) >= 2:
                t_vals = torch.tensor(vals, dtype=torch.float32)
                proc_stats[uid] = (float(t_vals.mean().item()), float(t_vals.std().item()))
            else:
                proc_stats[uid] = (0.0, 0.0)

        out_stats: dict[str, tuple[float, float]] = {}
        for uid, vals in out_vals_by_uid.items():
            if len(vals) >= 2:
                t_vals = torch.tensor(vals, dtype=torch.float32)
                out_stats[uid] = (float(t_vals.mean().item()), float(t_vals.std().item()))
            else:
                out_stats[uid] = (0.0, 0.0)

        raw_running_proc_by_traj: list[dict[int, float]] = [{} for _ in trajectory_segment_groups]
        running_out_by_traj: list[dict[int, float]] = [{} for _ in trajectory_segment_groups]
        cum_proc_vals_by_uid: dict[str, list[float]] = defaultdict(list)

        for traj_i, uid in enumerate(uids_by_traj):
            p_mean, p_std = proc_stats.get(uid, (0.0, 0.0))
            o_mean, o_std = out_stats.get(uid, (0.0, 0.0))
            norm_out = (
                (float(outcomes_by_traj[traj_i]) - o_mean) / (o_std + epsilon)
                if o_std > epsilon
                else 0.0
            )
            running_proc = 0.0
            running_out = 0.0
            policy_steps = policy_steps_by_traj[traj_i]
            tools_by_step = tools_by_traj[traj_i]
            for idx, ps in enumerate(reversed(policy_steps)):
                tools = tools_by_step.get(ps, [])
                is_expand = "expand" in tools
                proc_discount = (gamma if is_expand else 1.0) if idx > 0 else 0.0
                # Only discount POSITIVE terminal advantage; negative terminal advantage stays
                # undiscounted (1.0) so uncertain policies cannot stall to Turn 14 to dilute penalty.
                out_discount = (gamma if (is_expand and norm_out > 0.0) else 1.0) if idx > 0 else 0.0
                if "answer" in tools:
                    norm_step_proc = 0.0
                else:
                    raw_p = float(proc_imm_by_traj[traj_i].get(ps, 0.0))
                    norm_step_proc = (raw_p - p_mean) / (p_std + epsilon) if p_std > epsilon else 0.0
                running_proc = norm_step_proc + proc_discount * running_proc
                step_out = norm_out if idx == 0 else 0.0
                running_out = step_out + out_discount * running_out
                raw_running_proc_by_traj[traj_i][ps] = float(running_proc)
                running_out_by_traj[traj_i][ps] = float(running_out)
                if "answer" not in tools:
                    cum_proc_vals_by_uid[uid].append(float(running_proc))

        cum_proc_stats: dict[str, tuple[float, float]] = {}
        for uid, vals in cum_proc_vals_by_uid.items():
            if len(vals) >= 2:
                t_vals = torch.tensor(vals, dtype=torch.float32)
                cum_proc_stats[uid] = (float(t_vals.mean().item()), float(t_vals.std().item()))
            else:
                cum_proc_stats[uid] = (0.0, 0.0)

        lambda_ig = float(cfg.step_process_lambda) if float(cfg.step_process_lambda) > 0.0 else 0.30
        for traj_i, uid in enumerate(uids_by_traj):
            c_mean, c_std = cum_proc_stats.get(uid, (0.0, 0.0))
            em_val = ems_by_traj[traj_i]
            group_max_em = max_em_by_uid[uid]
            # Symmetric scale gate: full λ_ig on successful trajectories OR when the entire group
            # failed (norm_out == 0, where process IG is the sole learning signal); attenuated
            # symmetrically on failed trajectories in mixed groups so A_mean stays 0.0 and failed
            # trajectories in mixed groups remain strictly negative.
            if not cfg.phi_outcome_gate or em_val >= 1.0 or group_max_em < 1.0:
                proc_scale = lambda_ig
            else:
                proc_scale = lambda_ig * float(cfg.ig_failed_pos_gate)

            policy_steps = policy_steps_by_traj[traj_i]
            tools_by_step = tools_by_traj[traj_i]
            for ps in policy_steps:
                tools = tools_by_step.get(ps, [])
                r_out = running_out_by_traj[traj_i][ps]
                if "answer" in tools or c_std <= epsilon:
                    unit_proc = 0.0
                else:
                    raw_c = raw_running_proc_by_traj[traj_i][ps]
                    unit_proc = max(-3.0, min(3.0, (raw_c - c_mean) / (c_std + epsilon)))
                gated_proc = proc_scale * unit_proc
                adv_by_traj[traj_i][ps] = float(r_out + gated_proc)
                returns_by_traj[traj_i][ps] = float(r_out + lambda_ig * unit_proc)
    else:
        group_ids = _build_step_group(flat_keys, flat_uids)
        flat_traj_ids = [traj_i for traj_i, _ in owners]
        if separate_process:
            # Gate AFTER normalization so a uniformly failed group keeps its 0.2 exploration scale.
            normed = _step_norm_reward(
                torch.tensor(flat_outcome_returns, dtype=torch.float32),
                group_ids,
                traj_ids=flat_traj_ids,
            )
            normed += torch.tensor(flat_process_gates, dtype=torch.float32) * _step_norm_reward(
                torch.tensor(flat_process_returns, dtype=torch.float32),
                group_ids,
                traj_ids=flat_traj_ids,
            )
        else:
            # Preserve the original combined-return semantics when gating is disabled.
            normed = _step_norm_reward(
                torch.tensor(flat_returns, dtype=torch.float32),
                group_ids,
                traj_ids=flat_traj_ids,
            )
        for i, (traj_i, ps) in enumerate(owners):
            adv_by_traj[traj_i][ps] = float(normed[i].item())

    for traj_i, segs in enumerate(trajectory_segment_groups):
        # Traj-level maps for rollout dump / wandb (survive dedupe to last segment).
        dump_meta = {
            "step_rewards_by_policy_step": {
                str(k): float(v) for k, v in sorted(imm_by_traj[traj_i].items())
            },
            "step_returns_by_policy_step": {
                str(k): float(v) for k, v in sorted(returns_by_traj[traj_i].items())
            },
            "step_advantages_by_policy_step": {
                str(k): float(v) for k, v in sorted(adv_by_traj[traj_i].items())
            },
            "step_anchor_keys_by_policy_step": {
                str(k): str(v) for k, v in sorted(keys_by_traj[traj_i].items())
            },
            "step_advantage_scope": scope,
        }
        for output in segs:
            ps = int(output.extra_fields["sandgraph_policy_step"])
            output.extra_fields["step_advantage"] = adv_by_traj[traj_i][ps]
            reward_extra = dict(output.extra_fields.get("reward_extra_info") or {})
            reward_extra.update(dump_meta)
            output.extra_fields["reward_extra_info"] = reward_extra

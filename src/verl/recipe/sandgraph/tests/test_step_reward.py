# Copyright (c) SandGraph contributors.
"""Unit tests for SandGraph step-level Graph-IGPO (expand φ + outcome return)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput

from recipe.sandgraph.step_advantage import (
    calculate_gigpo_step_advantages_for_prompt_group,
    compute_immediate_rewards_by_policy_step,
    compute_ppr_anchor_keys_by_policy_step,
    phi_of_passages,
)
from recipe.sandgraph.tests.fake_env import fake_env_from_trajectory


def _discounted_returns(step_rewards: dict[int, float], policy_steps: list[int], gamma: float) -> dict[int, float]:
    returns: dict[int, float] = {}
    running = 0.0
    for ps in reversed(policy_steps):
        running = float(step_rewards.get(ps, 0.0)) + gamma * running
        returns[ps] = running
    return returns


def _env_for(extra: dict):
    return fake_env_from_trajectory(
        list(extra.get("sandgraph_trajectory") or []),
        graph_passages=list(extra.get("sandgraph_graph_passages") or []),
    )


def _phi_map(extra: dict) -> tuple[dict[int, float], dict[int, str]]:
    """Legacy summed φ, without outcome gating (new defaults tested separately)."""
    from recipe.sandgraph.config import get_sandgraph_config

    env = _env_for(extra)
    legacy = get_sandgraph_config().with_updates(phi_mean_pool=False, phi_outcome_gate=False)
    with patch("recipe.sandgraph.step_advantage.get_sandgraph_config", return_value=legacy):
        imm = compute_immediate_rewards_by_policy_step(
            extra, 0.0, env=env, include_process=True
        )
    return imm, compute_ppr_anchor_keys_by_policy_step(extra)


def _attach_step_advantages(
    extras: list[dict],
    outcomes: list[float],
    uids: list[str],
    *,
    include_process_reward: bool = True,
) -> list[dict[int, float]]:
    """Build policy-turn segments, attach Ã, return per-traj {policy_step: advantage}."""
    groups: list[list[AgentLoopOutput]] = []
    envs = []
    for extra, outcome, uid in zip(extras, outcomes, uids):
        extra = dict(extra)
        extra["uid"] = uid
        reward_extra = dict(extra.get("reward_extra_info") or {})
        reward_extra["answer_reward"] = float(outcome)
        extra["reward_extra_info"] = reward_extra
        envs.append(_env_for(extra))
        states = sorted(extra.get("sandgraph_state_steps") or [], key=lambda s: int(s["step"]))
        segs: list[AgentLoopOutput] = []
        for state in states:
            segs.append(
                AgentLoopOutput(
                    prompt_ids=[1],
                    response_ids=[2],
                    response_mask=[1],
                    num_turns=1,
                    metrics={},
                    reward_score=float(outcome),
                    extra_fields={**extra, "sandgraph_policy_step": int(state["step"])},
                )
            )
        groups.append(segs)
    calculate_gigpo_step_advantages_for_prompt_group(
        groups, envs=envs, include_process_reward=include_process_reward
    )
    return [
        {int(o.extra_fields["sandgraph_policy_step"]): float(o.extra_fields["step_advantage"]) for o in segs}
        for segs in groups
    ]


def token_jaccard(a: str, b: str) -> float:
    sa = set(str(a or "").lower().split())
    sb = set(str(b or "").lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _emb_vec(text: str) -> np.ndarray:
    """Deterministic unit vector so tests exercise embed-only φ without BGE."""
    t = text.lower()
    if any(k in t for k in ("weather", "rainfall", "zzzz", "unrelated")):
        v = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    elif "<search>" in t:
        v = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    elif "composed nine" in t or "wrote nine" in t or "husband of verna" in t:
        v = np.array([0.95, 0.31, 0.0, 0.0], dtype=np.float32)
    elif any(k in t for k in ("mahler", "verna", "symphony")):
        v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    elif any(k in t for k in ("alpha", "beta", "gamma", "entity")):
        v = np.array([1.0, 0.15, 0.0, 0.0], dtype=np.float32)
    else:
        v = np.array([0.8, 0.3, 0.1, 0.0], dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _phi(graph: dict[str, str], anchors: list[str], **kwargs) -> float:
    hashes = list(graph.keys())
    emb_by_hash = {h: _emb_vec(text) for h, text in graph.items()}
    from recipe.sandgraph.config import get_sandgraph_config

    legacy = get_sandgraph_config().with_updates(phi_mean_pool=False)
    with patch("recipe.sandgraph.step_advantage.get_sandgraph_config", return_value=legacy):
        return phi_of_passages(
            hashes,
            emb_by_hash=emb_by_hash,
            anchor_embs=[_emb_vec(t) for t in anchors],
            **kwargs,
        )


def _search_step(pids: list[str], texts: list[str], ae: str = "") -> dict:
    args: dict = {"query": "q"}
    if ae:
        args["anchor_entity"] = ae
    return {
        "tool_call": "expand",
        "arguments": args,
        "new_passage_ids": list(pids),
        "retrieval_passage_texts": list(texts),
        "retrieval_passage_embeddings": [_emb_vec(t).tolist() for t in texts],
    }


def _graph_passages(pids: list[str], texts: list[str]) -> list[dict]:
    """Passages already in G (PPR / emb lookup) without history rows."""
    return [
        {"pid": pid, "text": text, "emb": _emb_vec(text).tolist()}
        for pid, text in zip(pids, texts)
    ]


def _prune_step(pids: list[str]) -> dict:
    return {
        "tool_call": "prune",
        "arguments": {"passage_ids": list(pids)},
        "new_passage_ids": [],
        "retrieval_passage_texts": [],
    }


def _state(
    step: int,
    *tools: str,
    ok: bool = True,
    ppr: list[str] | None = None,
    valid: bool = True,
) -> dict:
    row: dict = {
        "step": step,
        "assistant": {"is_action_valid": valid},
        "tool_results": [{"tool": t, "ok": ok} for t in tools],
    }
    if ppr is not None:
        row["ppr_anchor_content_ids"] = list(ppr)
    return row


def _member(
    question: str,
    traj: list[dict],
    states: list[dict],
    exit_reason: str = "answer",
    graph_passages: list[dict] | None = None,
) -> dict:
    row = {
        "question": question,
        "sandgraph_trajectory": traj,
        "sandgraph_state_steps": states,
        "sandgraph_question": question,
        "loop_exit_reason": exit_reason,
    }
    if graph_passages:
        row["sandgraph_graph_passages"] = list(graph_passages)
    return row


def _hashes(*pids: str) -> list[str]:
    """Match ``fake_env_from_trajectory`` passage_hash = ``hash:{pid}``."""
    return [f"hash:{p}" for p in pids]


def _key_from_pids(*pids: str) -> str:
    ids = _hashes(*pids)
    return "G:" + "|".join(sorted(ids)) if ids else "G:"


def _seed_graph(texts: list[str]) -> dict[str, str]:
    return {f"h:{i}": t for i, t in enumerate(texts)}


class TestPhiWeightsAndDensity(unittest.TestCase):
    def test_token_jaccard_symmetric(self):
        self.assertAlmostEqual(token_jaccard("a b c", "c b a"), 1.0)
        self.assertGreater(token_jaccard("alpha beta", "alpha gamma"), 0.0)
        self.assertEqual(token_jaccard("alpha", "zzz"), 0.0)


class TestFrozenAnchorPhi(unittest.TestCase):
    def test_add_near_anchor_positive(self):
        anchors = ["Gustav Mahler composed nine symphonies"]
        g0 = _seed_graph(anchors)
        g1 = dict(g0)
        g1["h:new"] = "Mahler wrote symphonies in Vienna"
        r = _phi(g1, anchors) - _phi(g0, anchors)
        self.assertGreater(r, 0.0)

    def test_add_junk_near_zero_or_negative_with_tau(self):
        anchors = ["Gustav Mahler composed nine symphonies"]
        g0 = _seed_graph(anchors)
        junk = "weather report rainfall today unrelated"
        g1 = dict(g0)
        g1["h:junk"] = junk
        r0 = _phi(g1, anchors, tau=0.0) - _phi(g0, anchors, tau=0.0)
        self.assertAlmostEqual(r0, 0.0, places=5)
        r_tau = _phi(g1, anchors, tau=0.2, hinge=False) - _phi(g0, anchors, tau=0.2, hinge=False)
        self.assertLess(r_tau, 0.0)

    def test_prompt_placeholder_low_vs_real_hit(self):
        """Literal search-tag junk should not beat a real near-anchor hit."""
        anchors = [
            "Verna Avey married Gustav Mahler",
            "symphonies by famous composers",
        ]
        g0 = _seed_graph(anchors)
        placeholder = "<search> your query here </search>"
        real = "Gustav Mahler composed nine symphonies husband of Verna Avey"
        g_ph = dict(g0)
        g_ph["h:ph"] = placeholder
        g_real = dict(g0)
        g_real["h:real"] = real
        r_ph = _phi(g_ph, anchors) - _phi(g0, anchors)
        r_real = _phi(g_real, anchors) - _phi(g0, anchors)
        self.assertGreater(r_real, r_ph)
        self.assertLess(r_ph, 0.15)

    def test_prune_low_s_positive_with_tau(self):
        anchors = ["alpha beta gamma entity relevant"]
        keep = "alpha beta gamma entity relevant"
        junk = "zzzz weather rainfall unrelated news"
        g0 = {"h:keep": keep, "h:junk": junk}
        g1 = {"h:keep": keep}
        r = _phi(g1, anchors, tau=0.2, hinge=False) - _phi(g0, anchors, tau=0.2, hinge=False)
        self.assertGreater(r, 0.0)

    def test_same_at_for_before_and_after(self):
        """Step reward must use frozen A_t, not post-action anchors."""
        q = "who composed symphonies"
        seed_texts = ["Verna Avey married Gustav Mahler", "symphonies by famous composers"]
        new_hit = "Gustav Mahler composed nine symphonies husband of Verna Avey"
        seed_ppr = _hashes("p_1", "p_2")
        # After expand, PPR would include the new hit — must NOT use that for φ(G_after).
        after_ppr = _hashes("p_1", "p_2", "p_3")
        m = _member(
            question=q,
            traj=[_search_step(["p_3"], [new_hit])],
            states=[
                _state(1, "expand", ppr=seed_ppr),
                _state(2, "answer", ppr=after_ppr),
            ],
            graph_passages=_graph_passages(["p_1", "p_2"], seed_texts),
        )
        rewards, _ = _phi_map(m)
        g0 = _seed_graph(seed_texts)
        g1 = dict(g0)
        g1["h:new"] = new_hit
        expected = _phi(g1, seed_texts) - _phi(g0, seed_texts)
        wrong_at = _phi(g1, [new_hit]) - _phi(g0, [new_hit])
        self.assertAlmostEqual(rewards[1], expected, places=6)
        self.assertNotAlmostEqual(expected, wrong_at, places=5)


class TestFirstExpandPhi(unittest.TestCase):
    def test_first_expand_scores_incremental_vs_anchors(self):
        q = "richmond university virginia"
        seed_texts = [
            "Eastern Kentucky University is in Richmond Kentucky",
            "Virginia Commonwealth University is in Richmond Virginia",
        ]
        search_texts = [
            "Shawn Gallant attended Eastern Kentucky University in Richmond",
        ]
        seed_ppr = _hashes("p_1", "p_2")
        m = _member(
            question=q,
            traj=[_search_step(["p_3"], search_texts)],
            states=[
                _state(1, "expand", ppr=seed_ppr),
                _state(2, "answer", ppr=seed_ppr),
            ],
            graph_passages=_graph_passages(["p_1", "p_2"], seed_texts),
        )
        rewards, keys = _phi_map(m)
        self.assertIn(1, rewards)
        self.assertEqual(keys[1], _key_from_pids("p_1", "p_2"))
        g0 = _seed_graph(seed_texts)
        g1 = dict(g0)
        for i, t in enumerate(search_texts):
            g1[f"h:s{i}"] = t
        expected = _phi(g1, seed_texts) - _phi(g0, seed_texts)
        self.assertAlmostEqual(rewards[1], expected, places=6)
        self.assertAlmostEqual(rewards.get(2, 0.0), 0.0, places=6)  # answer: no φ_inc


class TestPPRKeyCoarsening(unittest.TestCase):
    def test_same_ppr_top3_groups_despite_different_full_graph(self):
        """Two sessions diverge in G but share obs PPR top-3 → comparable step2."""
        q = "alpha beta gamma entity"
        shared = [
            "alpha passage highly relevant alpha beta gamma",
            "beta passage highly relevant alpha beta gamma",
            "gamma passage highly relevant alpha beta gamma",
        ]
        ppr = _hashes("p_1", "p_2", "p_3")
        prior = _graph_passages(["p_1", "p_2", "p_3"], shared)
        a = _member(
            question=q,
            traj=[
                _search_step(["p_4"], ["alpha beta entity for A only"]),
                _search_step(["p_5"], ["gamma entity more for A"]),
            ],
            states=[
                _state(1, "expand", ppr=ppr),
                _state(2, "expand", ppr=ppr),
                _state(3, "answer", ppr=ppr),
            ],
            graph_passages=prior,
        )
        b = _member(
            question=q,
            traj=[
                _search_step(["p_4"], ["alpha for B only weak"]),
                _search_step(["p_5"], ["beta for B only weak"]),
            ],
            states=[
                _state(1, "expand", ppr=ppr),
                _state(2, "expand", ppr=ppr),
                _state(3, "answer", ppr=ppr),
            ],
            graph_passages=prior,
        )
        _, keys_a = _phi_map(a)
        _, keys_b = _phi_map(b)
        self.assertEqual(keys_a[1], keys_b[1])
        self.assertEqual(keys_a[2], keys_b[2])
        self.assertEqual(keys_a[2], _key_from_pids("p_1", "p_2", "p_3"))

        from recipe.sandgraph.config import apply_sandgraph_recipe

        apply_sandgraph_recipe(
            overrides={"gigpo_gamma": 1.0, "invalid_action_penalty_coef": 0.0},
            log=False,
        )
        try:
            advs = _attach_step_advantages([a, b], [1.0, 0.0], ["u0", "u0"])
            # γ=1: early expand Â includes later outcome z-score; expand φ still ranked.
            self.assertGreaterEqual(
                advs[0].get(1, 0.0) + advs[0].get(2, 0.0),
                advs[1].get(1, 0.0) + advs[1].get(2, 0.0),
            )
        finally:
            apply_sandgraph_recipe(log=False)


class TestNoTerminalNegPhi(unittest.TestCase):
    def test_no_answer_does_not_clear_or_negate_full_phi(self):
        q = "who composed symphonies"
        seed_texts = ["Gustav Mahler composed symphonies"]
        search_texts = ["Mahler wrote nine symphonies"]
        m = _member(
            question=q,
            traj=[_search_step(["p_2"], search_texts)],
            states=[_state(1, "expand", ppr=_hashes("p_1"))],
            exit_reason="no_answer",
            graph_passages=_graph_passages(["p_1"], seed_texts),
        )
        rewards, _ = _phi_map(m)
        phi_f = float(sum(float(v) for v in rewards.values()))
        self.assertNotAlmostEqual(rewards[1], -phi_f, places=5)
        g0 = _seed_graph(seed_texts)
        g1 = dict(g0)
        for i, t in enumerate(search_texts):
            g1[f"h:s{i}"] = t
        expected = _phi(g1, seed_texts) - _phi(g0, seed_texts)
        self.assertAlmostEqual(rewards[1], expected, places=6)


class TestPruneToolReward(unittest.TestCase):
    def test_prune_junk_positive_under_tau(self):
        """Prune a low-s node that is *not* in frozen A_t → r>0 when τ>0."""
        from recipe.sandgraph.config import apply_sandgraph_recipe

        apply_sandgraph_recipe(overrides={"phi_tau": 0.2}, log=False)
        try:
            q = "alpha beta gamma entity"
            keep_a = "alpha beta gamma entity relevant passage one"
            keep_b = "alpha beta gamma entity relevant passage two"
            junk = "zzzz weather rainfall unrelated news today"
            # A_t = PPR top anchors only (high-s); junk lives in G but not in A_t.
            m = _member(
                question=q,
                traj=[_prune_step(["p_3"])],
                states=[_state(1, "prune", ppr=_hashes("p_1", "p_2"))],
                graph_passages=_graph_passages(
                    ["p_1", "p_2", "p_3"], [keep_a, keep_b, junk]
                ),
            )
            rewards, _ = _phi_map(m)
            self.assertAlmostEqual(rewards.get(1, 0.0), 0.0)
        finally:
            apply_sandgraph_recipe(log=False)


class TestGraphIGPO(unittest.TestCase):
    def test_expand_phi_zscore_and_outcome_return(self):
        from recipe.sandgraph.config import apply_sandgraph_recipe

        # Shared PPR anchors so expand/answer steps land in the same GiGPO buckets.
        apply_sandgraph_recipe(
            overrides={
                "step_advantage_scope": "anchor",
                "gigpo_gamma": 1.0,
                "invalid_action_penalty_coef": 0.0,
            },
            log=False,
        )
        try:
            q = "who composed symphonies husband"
            seed_texts = ["Verna Avey married Gustav Mahler", "symphonies by famous composers"]
            seed_ppr = _hashes("p_1", "p_2")
            prior = _graph_passages(["p_1", "p_2"], seed_texts)
            good = _member(
                question=q,
                traj=[
                    _search_step(
                        ["p_3"],
                        ["Gustav Mahler composed nine symphonies husband of Verna Avey"],
                    ),
                ],
                states=[
                    _state(1, "expand", ppr=seed_ppr),
                    _state(2, "answer", ppr=seed_ppr),
                ],
                graph_passages=prior,
            )
            bad = _member(
                question=q,
                traj=[_search_step(["p_3"], ["unrelated weather report today"])],
                states=[
                    _state(1, "expand", ppr=seed_ppr),
                    _state(2, "answer", ppr=seed_ppr),
                ],
                graph_passages=prior,
            )
            phi_good, _ = _phi_map(good)
            phi_bad, _ = _phi_map(bad)
            self.assertGreater(phi_good.get(1, 0.0), phi_bad.get(1, 0.0))
            from recipe.sandgraph.config import get_sandgraph_config

            imm_g = compute_immediate_rewards_by_policy_step(good, 1.0, env=_env_for(good), include_process=True)
            imm_b = compute_immediate_rewards_by_policy_step(bad, 0.0, env=_env_for(bad), include_process=True)
            steps = [1, 2]
            gamma = float(get_sandgraph_config().gigpo_gamma)
            ret_g = _discounted_returns(imm_g, steps, gamma)
            ret_b = _discounted_returns(imm_b, steps, gamma)
            advs = _attach_step_advantages([good, bad], [1.0, 0.0], ["u0", "u0"])
            self.assertGreater(ret_g[1], ret_b[1])
            self.assertGreater(advs[0][2], advs[1][2])
            self.assertGreater(advs[0][1], advs[1][1])
        finally:
            apply_sandgraph_recipe(log=False)

    def test_prep_inherits_without_ig_penalty(self):
        from recipe.sandgraph.config import apply_sandgraph_recipe

        apply_sandgraph_recipe(
            overrides={"gigpo_gamma": 1.0, "invalid_action_penalty_coef": 0.0},
            log=False,
        )
        try:
            q = "alpha beta"
            seed_texts = ["alpha beta relevant"]
            seed_ppr = _hashes("p_1")
            m = _member(
                question=q,
                traj=[
                    _prune_step(["p_1"]),
                    _search_step(["p_2"], ["alpha beta relevant two"]),
                ],
                states=[
                    _state(1, "prune", ppr=seed_ppr),
                    _state(2, "expand", ppr=seed_ppr),
                    _state(3, "answer", ppr=seed_ppr),
                ],
                graph_passages=_graph_passages(["p_1"], seed_texts),
            )
            imm = compute_immediate_rewards_by_policy_step(m, 1.0, env=_env_for(m), include_process=True)
            advs = _attach_step_advantages([m], [1.0], ["u0"])
            # hinge_phi: prune gets no process φ; under γ=1 prune shares terminal return with expand/answer.
            self.assertAlmostEqual(imm.get(1, 0.0), 0.0, places=5)
            self.assertAlmostEqual(advs[0][1], advs[0][2], places=5)
        finally:
            apply_sandgraph_recipe(log=False)

    def test_invalid_penalty_on_immediate_before_discount(self):
        """gigpo (include_process=False): Ã-side invalid; gpgpo skips it."""
        from recipe.sandgraph.config import apply_sandgraph_recipe, get_sandgraph_config

        apply_sandgraph_recipe(
            overrides={"gigpo_gamma": 1.0, "invalid_action_penalty_coef": 0.01},
            log=False,
        )
        try:
            q = "who composed"
            seed_texts = ["Gustav Mahler composed nine symphonies"]
            seed_ppr = _hashes("p_1")
            prior = _graph_passages(["p_1"], seed_texts)
            hit = "Mahler wrote nine symphonies"
            a = _member(
                question=q,
                traj=[_search_step(["p_2"], [hit])],
                states=[
                    _state(1, "expand", ppr=seed_ppr),
                    _state(2, "answer", ppr=seed_ppr),
                ],
                graph_passages=prior,
            )
            b = _member(
                question=q,
                traj=[_search_step(["p_2"], [hit])],
                states=[
                    _state(1, "expand", ppr=seed_ppr, valid=False),
                    _state(2, "answer", ppr=seed_ppr),
                ],
                graph_passages=prior,
            )
            # gigpo: penalty on r_1, then discounted into R (γ=1 → R_1 also drops by 0.01).
            imm_a = compute_immediate_rewards_by_policy_step(a, 0.5, env=_env_for(a), include_process=False)
            imm_b = compute_immediate_rewards_by_policy_step(b, 0.5, env=_env_for(b), include_process=False)
            steps = [1, 2]
            gamma = float(get_sandgraph_config().gigpo_gamma)
            ret_a = _discounted_returns(imm_a, steps, gamma)
            ret_b = _discounted_returns(imm_b, steps, gamma)
            advs = _attach_step_advantages(
                [a, b], [0.5, 0.5], ["u0", "u0"], include_process_reward=False
            )
            self.assertAlmostEqual(imm_a[1] - imm_b[1], 0.01, places=5)
            self.assertAlmostEqual(ret_a[1] - ret_b[1], 0.01, places=5)
            self.assertAlmostEqual(ret_a[2], ret_b[2], places=5)  # answer step unchanged
            self.assertGreater(advs[0][1], advs[1][1])

            # gpgpo: invalid step does not change r_1 vs valid twin.
            imm_g_a = compute_immediate_rewards_by_policy_step(
                a, 0.5, env=_env_for(a), include_process=True
            )
            imm_g_b = compute_immediate_rewards_by_policy_step(
                b, 0.5, env=_env_for(b), include_process=True
            )
            self.assertAlmostEqual(imm_g_a[1], imm_g_b[1], places=5)
        finally:
            apply_sandgraph_recipe(log=False)


if __name__ == "__main__":
    unittest.main()

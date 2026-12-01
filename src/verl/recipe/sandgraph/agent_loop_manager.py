# Copyright (c) SandGraph contributors.
"""SandGraph generation manager: verl entry + in-process multi-turn loop (Search-R1 style).

Owns trajectories/envs, cross-env tool/NER batching, and vLLM generation via
``LLMServerClient``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import torch
from tensordict import TensorDict

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.protocol import DataProto
from verl.trainer.main_ppo_sync import ReplayBuffer
from verl.utils import hf_tokenizer
from verl.utils import tensordict_utils as tu
from verl.utils.chat_template import get_apply_chat_template_kwargs
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.fs import copy_to_local
from verl.utils.ray_utils import auto_await
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.llm_server import LLMServerClient

from recipe.sandgraph.tq_writer import write_agent_outputs_to_tq

from src.common.embedding_client import create_embedding_client, default_embedding_model
from src.common.env import (
    require_embedding_base_url,
    require_ner_http_url,
    require_retrieve_url,
)
from src.common.ner_http_client import NerHttpClient
from src.common.prompt_budget import get_prompt_ids
from recipe.sandgraph.config import SandgraphConfig
from src.pipeline.graph_env import LocalGraphEnv
from src.pipeline.embed_ner_batch_executor import EmbedNerBatchExecutor
from src.pipeline.prompt import (
    ACTION_BODY_RE,
    INVALID_ACTION_ERROR,
    ParsedAction,
    STOP_SEQUENCES,
    THINK_BODY_RE,
    action_search_text,
    parse_action_payload,
    parse_combined_prune_and_expand,
    extract_reasoning_note,
    postprocess_response,
)
from src.common.retrieval_http_client import RetrievalHttpClient

logger = logging.getLogger(__name__)


def _mean_gt_prompt_logprob(logprobs: Sequence[float], gt_start: int, gt_end: int) -> float:
    """Mean logprob of prompt tokens ``[gt_start, gt_end)`` (shifted by 1 for extract_prompt_logprobs)."""
    if gt_end <= gt_start or gt_start < 1 or not logprobs:
        return 0.0
    slice_ = [float(v) for v in logprobs[gt_start - 1 : gt_end - 1]]
    if not slice_:
        return 0.0
    return float(sum(slice_) / len(slice_))


@dataclass
class RolloutTimingReport:
    """Scalar phase timings for one manager batch (logged once after TQ write)."""

    num_trajectories: int = 0
    num_turns: int = 0
    total_s: float = 0.0
    seed_s: float = 0.0
    gen_s: float = 0.0
    tool_s: float = 0.0
    finalize_s: float = 0.0
    score_s: float = 0.0
    tq_write_s: float = 0.0
    q_ent_nonempty_frac: float = 0.0


SegmentKind = Literal["policy", "verify"]


@dataclass
class PolicyTurnSegment:
    """One training segment: fresh step prompt + assistant (or verify) tokens.

    ``segment_kind="verify"`` shares ``policy_step`` with the ``<verify>`` policy turn
    so it inherits that step's advantage.
    """

    policy_step: int
    prompt_ids: list[int]
    response_ids: list[int] = field(default_factory=list)
    prompt_messages: list[dict[str, Any]] = field(default_factory=list)
    # Obs PPR top-k passage content ids at step start (GiGPO key; before a_t).
    ppr_anchor_content_ids: list[str] = field(default_factory=list)
    active_passage_hashes: list[str] = field(default_factory=list)
    segment_text: str = ""
    parsed_actions: list[Any] = field(default_factory=list)
    assistant_message: dict[str, Any] | None = None
    is_action_valid: bool = True
    segment_kind: SegmentKind = "policy"

    def append_assistant_tokens(self, token_ids: list[int]) -> None:
        if token_ids:
            self.response_ids.extend(token_ids)


@dataclass
class TrajectoryState:
    uid: str
    session_id: int
    raw_prompt: list[dict[str, Any]]
    extra_info: dict[str, Any]
    global_steps: int
    validate: bool
    index: int
    reward_model: Any
    data_source: str

    request_id: str = field(default_factory=lambda: uuid4().hex)
    env: Any | None = None  # live ``LocalGraphEnv``, owned by manager
    extra_fields: dict[str, Any] = field(default_factory=dict)
    turn_segments: list[PolicyTurnSegment] = field(default_factory=list)
    state_steps: list[dict[str, Any]] = field(default_factory=list)
    active: bool = True
    policy_step: int = 0

    def __post_init__(self) -> None:
        info = self.extra_info or {}
        self.extra_fields.update(
            {
                "sandgraph_terminal": False,
                "pred_answer": "",
                "loop_exit_reason": "",
                "sandgraph_extra_info": dict(info),
            }
        )
        raw = info.get("corpus_dataset") or info.get("dataset") or info.get("data_source") or "musique"
        self.extra_fields["sandgraph_corpus_dataset"] = str(raw).strip().removeprefix("sandgraph/")

        question = ""
        for key in ("question", "query", "problem"):
            val = info.get(key)
            if isinstance(val, str) and val.strip():
                question = val.strip()
                break
        if not question:
            for msg in reversed(self.raw_prompt):
                if msg.get("role") == "user" and str(msg.get("content") or "").strip():
                    question = str(msg["content"]).strip()
                    break
        if not question:
            raise ValueError("SandGraph: no question found in extra_info or user message.")
        self.extra_fields["sandgraph_question"] = question

    def begin_policy_turn(
        self,
        prompt_ids: list[int],
        prompt_messages: list[dict[str, Any]] | None = None,
        ppr_anchor_content_ids: list[str] | None = None,
        active_passage_hashes: list[str] | None = None,
    ) -> PolicyTurnSegment:
        self.policy_step += 1
        segment = PolicyTurnSegment(
            policy_step=self.policy_step,
            prompt_ids=list(prompt_ids),
            prompt_messages=list(prompt_messages or []),
            ppr_anchor_content_ids=[str(x) for x in (ppr_anchor_content_ids or []) if str(x).strip()],
            active_passage_hashes=[str(x) for x in (active_passage_hashes or []) if str(x).strip()],
        )
        self.turn_segments.append(segment)
        return segment

    def begin_verify_turn(
        self,
        policy_step: int,
        prompt_ids: list[int],
        prompt_messages: list[dict[str, Any]] | None = None,
    ) -> PolicyTurnSegment:
        """Segment for the verify sub-call; does not become ``current_segment``."""
        segment = PolicyTurnSegment(
            policy_step=policy_step,
            prompt_ids=list(prompt_ids),
            prompt_messages=list(prompt_messages or []),
            segment_kind="verify",
        )
        self.turn_segments.append(segment)
        return segment

    @property
    def current_segment(self) -> PolicyTurnSegment | None:
        for segment in reversed(self.turn_segments):
            if segment.segment_kind == "policy":
                return segment
        return None

    def terminate(self, reason: str) -> None:
        self.active = False
        if not self.extra_fields.get("loop_exit_reason"):
            self.extra_fields["loop_exit_reason"] = reason

    def generation_request_id(self) -> str:
        return f"{self.request_id}:t{self.policy_step}"


@dataclass
class _ToolTurnWork:
    """One traj × one tool; action lives on ``segment.parsed_actions[0]``."""

    traj: TrajectoryState
    segment: PolicyTurnSegment
    tool_result: dict[str, Any] | None = None

    @property
    def action(self) -> ParsedAction:
        return self.segment.parsed_actions[0]


class SandGraphGenerationManager:
    """Verl rollout entry + step-independent multi-turn loop (fresh Graph State each turn)."""

    def __init__(
        self,
        tokenizer: Any,
        llm_client: LLMServerClient,
        config: SandgraphConfig,
        rollout_config: RolloutConfig,
        hydra_config: Any | None = None,
        replay_buffer: ReplayBuffer | None = None,
        reward_loop_worker_handles=None,
    ) -> None:
        self.tokenizer = tokenizer
        self.llm_client = llm_client
        self.hydra_config = hydra_config
        self.replay_buffer = replay_buffer
        self.reward_loop_worker_handles = reward_loop_worker_handles
        self.rollout_config = rollout_config
        self.prompt_length = int(config.max_prompt_length)
        self.response_length = int(config.max_response_length)
        self.last_timing_report: RolloutTimingReport | None = None
        self._sampling_params: dict[str, Any] = {}
        self._verify_sampling_params: dict[str, Any] = {}

        retrieve_url = require_retrieve_url()
        ner_url = require_ner_http_url()
        embed_base = require_embedding_base_url()
        model = (os.environ.get("EMBEDDING_MODEL") or default_embedding_model()).strip()
        client = create_embedding_client(model=model, base_url=embed_base)
        self.config = config.with_updates(embedding_model=client)
        self.embed_ner_batch_executor = EmbedNerBatchExecutor(
            config=self.config,
            retrieval_client=RetrievalHttpClient(retrieve_url=retrieve_url),
            ner_client=NerHttpClient(ner_url),
        )

    @classmethod
    @auto_await
    async def create(
        cls,
        config,
        reward_loop_worker_handles=None,
        replay_buffer: ReplayBuffer = None,
        llm_server_manager=None,
        **_unused,
    ):
        """``**_unused`` absorbs verl AgentLoopManager.create kwargs (e.g. teacher_client)."""
        from recipe.sandgraph.config import apply_sandgraph_recipe

        if llm_server_manager is None:
            raise ValueError("SandGraphGenerationManager.create requires llm_server_manager.")

        sandgraph_cfg = apply_sandgraph_recipe(config)

        # In-process rewrite: one LLMServerClient load-balances all vLLM replicas.
        # agent.num_workers is unused for spawning (train sets 1); replicas must match GPUs.
        nnodes = int(config.trainer.nnodes)
        n_gpus_per_node = int(config.trainer.n_gpus_per_node)
        world_size = nnodes * n_gpus_per_node
        tp_size = int(config.actor_rollout_ref.rollout.get("tensor_model_parallel_size", 1) or 1)
        expected_replicas = max(1, world_size // tp_size)
        n_replicas = len(llm_server_manager.get_addresses())
        if n_replicas != expected_replicas:
            raise ValueError(
                f"SandGraph expects {expected_replicas} vLLM replica(s) "
                f"(world_size={world_size}, tp_size={tp_size}), got {n_replicas}."
            )

        client = llm_server_manager.get_client()
        logger.info(
            "SandGraph rollout using LLMServerClient load balancer over %d replica(s) "
            "(world_size=%d)",
            n_replicas,
            world_size,
        )

        rollout_config: RolloutConfig = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
        model_config: HFModelConfig = omega_conf_to_dataclass(config.actor_rollout_ref.model)
        local_path = copy_to_local(model_config.path, use_shm=model_config.get("use_shm", False))
        tokenizer = hf_tokenizer(local_path, trust_remote_code=config.data.get("trust_remote_code", False))
        prompt_length = int(config.data.max_prompt_length)
        response_length = int(config.data.max_response_length)
        if rollout_config.prompt_length != prompt_length or rollout_config.response_length != response_length:
            raise ValueError(
                "SandGraph requires rollout prompt_length/response_length to match "
                f"data.max_prompt_length/max_response_length "
                f"(rollout {rollout_config.prompt_length}/{rollout_config.response_length}, "
                f"data {prompt_length}/{response_length}). "
                "Set only data.max_*; rollout.yaml inherits via oc.select."
            )
        multi_turn = rollout_config.multi_turn
        max_turns = int(getattr(multi_turn, "max_turns", None) or multi_turn.max_assistant_turns)
        sandgraph_cfg = sandgraph_cfg.with_updates(
            max_turns=max_turns,
            max_prompt_length=prompt_length,
            max_response_length=response_length,
            apply_chat_template_kwargs=get_apply_chat_template_kwargs(config.data),
        )
        manager = cls(
            tokenizer,
            client,
            sandgraph_cfg,
            rollout_config,
            hydra_config=config,
            replay_buffer=replay_buffer,
            reward_loop_worker_handles=reward_loop_worker_handles,
        )
        logger.info(
            "SandGraph passage client ready retrieve_topk=%s max_turns=%s",
            manager.config.retrieve_topk,
            manager.config.max_turns,
        )
        return manager

    @auto_await
    async def generate_sequences(self, prompts: TensorDict) -> None:
        global_steps = int(tu.get_non_tensor_data(prompts, "global_steps", 0))
        validate = bool(tu.get_non_tensor_data(prompts, "validate", False))
        partition_id = "val" if validate else "train"
        uids = [str(uid) for uid in prompts["uid"]]
        self.replay_buffer.add(
            partition_id,
            {uid: {"global_steps": global_steps, "status": "running"} for uid in uids},
        )

        batch = prompts.exclude("validate") if "validate" in prompts.keys() else prompts
        sampling = self._sampling_kwargs(validate)
        batch_global_steps = batch["global_steps"] if "global_steps" in batch else 0
        trajectories: list[TrajectoryState] = []
        prompt_uids: set[str] = set()
        keys = batch.keys()
        for i in range(len(batch)):
            uid = str(batch["uid"][i])
            prompt_uids.add(uid)
            n = int(batch["__rollout_n__"][i]) if "__rollout_n__" in keys else int(sampling.n)
            for session_id in range(n):
                traj = TrajectoryState(
                    uid=uid,
                    session_id=session_id,
                    raw_prompt=list(batch["raw_prompt"][i]),
                    extra_info=dict((batch["extra_info"][i] if "extra_info" in keys else None) or {}),
                    global_steps=int(batch_global_steps),
                    validate=validate,
                    index=int(batch["index"][i]) if "index" in keys else i,
                    reward_model=batch["reward_model"][i] if "reward_model" in keys else None,
                    data_source=str(batch["data_source"][i]) if "data_source" in keys else "",
                )
                traj.env = LocalGraphEnv(
                    config=self.config,
                    question=str(traj.extra_fields["sandgraph_question"]),
                )
                trajectories.append(traj)

        # Flat list: every policy-turn segment from every trajectory in this rollout batch.
        # Keep traj.env alive through scoring so GiGPO can read graph stores directly.
        segment_outputs = await self.run_batch(trajectories, self._policy_sampling_params(validate))

        adv_estimator = self.hydra_config.algorithm.get("adv_estimator", "gpgpo")

        t0 = time.perf_counter()
        await self.score_agent_outputs(
            segment_outputs, trajectories, adv_estimator=adv_estimator
        )
        score_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        # TQ put first; then register success tags locally so sample() does not race the poll thread.
        success_tags = await write_agent_outputs_to_tq(
            segment_outputs,
            tokenizer=self.tokenizer,
            prompt_length=self.prompt_length,
            response_length=self.response_length,
            partition_id=partition_id,
            prompt_uids=sorted(prompt_uids),
            global_steps=int(batch_global_steps),
        )
        tq_write_s = time.perf_counter() - t0
        if not success_tags:
            raise RuntimeError(
                f"SandGraph TQ write produced 0 success segments "
                f"(raw_outputs={len(segment_outputs)} global_steps={global_steps} "
                f"partition={partition_id})"
            )
        self.replay_buffer.add(partition_id, success_tags)

        if self.last_timing_report is not None:
            report = self.last_timing_report
            report.score_s = score_s
            report.tq_write_s = tq_write_s
            report.total_s += score_s + tq_write_s
            timing_on = os.environ.get("SANDGRAPH_ROLLOUT_TIMING", "1").strip().lower()
            if timing_on not in ("0", "false", "no", "off"):
                logger.info(
                    "[SandGraphRolloutTiming] trajectories=%s turns=%s total=%.2fs "
                    "seed=%.2fs gen=%.2fs tool=%.2fs finalize=%.2fs score=%.2fs tq_write=%.2fs "
                    "q_ent_nonempty_frac=%.3f success_segments=%s",
                    report.num_trajectories,
                    report.num_turns,
                    report.total_s,
                    report.seed_s,
                    report.gen_s,
                    report.tool_s,
                    report.finalize_s,
                    report.score_s,
                    report.tq_write_s,
                    report.q_ent_nonempty_frac,
                    len(success_tags),
                )

        self.replay_buffer.add(
            partition_id,
            {uid: {"global_steps": global_steps, "status": "finished"} for uid in uids},
        )

    def _sampling_kwargs(self, validate: bool) -> Any:
        """Train uses top-level ``rollout_config``; val uses ``rollout_config.val_kwargs``."""
        return self.rollout_config.val_kwargs if validate else self.rollout_config

    def _policy_sampling_params(self, validate: bool) -> dict[str, Any]:
        """Full vLLM sampling dict for policy generate (incl. stop / max_tokens)."""
        sampling = self._sampling_kwargs(validate)
        stops = (
            [s for s in STOP_SEQUENCES if s != "</prune>"]
            if bool(getattr(self.config, "enable_combined_prune_expand", False))
            else list(STOP_SEQUENCES)
        )
        return {
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "repetition_penalty": float(self.rollout_config.repetition_penalty),
            # No rollout logprobs: policy postprocess retokenizes; trainer recomputes old_log_probs.
            "logprobs": False,
            "max_tokens": int(self.config.max_response_length),
            "stop": stops,
            "include_stop_str_in_output": True,
        }

    async def run_batch(
        self,
        trajectories: list[TrajectoryState],
        sampling_params: dict[str, Any],
    ) -> list[AgentLoopOutput]:
        self._sampling_params = dict(sampling_params)
        self._verify_sampling_params = {**self._sampling_params, "stop": ["</result>"]}
        logger.info("[SandGraph] run_batch effective sampling_params: %s", self._sampling_params)
        report = RolloutTimingReport(num_trajectories=len(trajectories))
        t_batch = time.perf_counter()
        max_turns = self.config.max_turns
        
        t0 = time.perf_counter()
        ner_stats = await self.batch_episode_question_ner(
            [traj.env for traj in trajectories if traj.env is not None],
        )
        report.seed_s = time.perf_counter() - t0
        report.q_ent_nonempty_frac = float(ner_stats.get("q_ent_nonempty_frac") or 0.0)
        if trajectories:
            logger.info(
                "[SandGraph] episode question NER: total=%s requested=%s nonempty=%s frac=%.3f (%.2fs)",
                ner_stats.get("total", 0),
                ner_stats.get("requested", 0),
                ner_stats.get("nonempty", 0),
                report.q_ent_nonempty_frac,
                report.seed_s,
            )

        # ``max_turns`` retrieval-capable turns + one final turn with expand disabled.
        for turn_index in range(max_turns + 1):
            active = [traj for traj in trajectories if traj.active]
            if not active:
                break
            allow_retrieval = turn_index < max_turns
            t0 = time.perf_counter()
            await self._generate_turn(active, final_turn=(not allow_retrieval))
            report.gen_s += time.perf_counter() - t0
            t0 = time.perf_counter()
            await self._execute_tools_turn(active, allow_retrieval)
            report.tool_s += time.perf_counter() - t0
            report.num_turns = turn_index + 1
        t0 = time.perf_counter()
        segment_outputs = self._finalize_outputs(trajectories)
        report.finalize_s = time.perf_counter() - t0
        report.total_s = time.perf_counter() - t_batch
        report.score_s = 0.0
        report.tq_write_s = 0.0
        self.last_timing_report = report
        return segment_outputs

    async def batch_episode_question_ner(self, envs: list[Any]) -> dict[str, Any]:
        """Cross-env: batch NER/encode episode questions into each env query-seed store."""
        questions = [str(getattr(env, "question", "") or "").strip() for env in envs]
        seeds = await asyncio.to_thread(self.embed_ner_batch_executor.encode_questions, questions)

        nonempty = 0
        requested = 0
        for env, seed in zip(envs, seeds, strict=True):
            if not seed.query:
                continue
            requested += 1
            env.store_query_ner(
                seed.query,
                seed.entities,
                seed.entity_embeddings,
                seed.query_embedding,
            )
            if any(str(e).strip() for e in (seed.entities or [])):
                nonempty += 1

        return {
            "total": len(envs),
            "requested": requested,
            "nonempty": nonempty,
            "q_ent_nonempty_frac": nonempty / max(len(envs), 1),
        }

    async def batch_expand(self, works: list[_ToolTurnWork]) -> list[dict[str, Any]]:
        """Cross-env expand: shared retrieve/NER/encode → apply. Results aligned 1:1 with ``works``."""
        queries = [
            " ".join(str(work.action.arguments.get("query") or "").strip().split())
            for work in works
        ]
        if not works:
            return []
        # Apply the macro's prune before computing frontier anchors and before retrieval.
        prune_results = []
        for work in works:
            ids = work.action.arguments.get("prune_passage_ids")
            prune_results.append(
                work.traj.env.prune(ids, passive=False, record_history=False) if ids else None
            )
        retrieval_kwargs: dict[str, Any] = {}
        if self.config.enable_retrieve_exclude_hashes:
            retrieval_kwargs["exclude_hashes_batch"] = [
                work.traj.env.get_blocked_passage_hashes() for work in works
            ]
        if self.config.retrieve_anchor_boost > 0:
            retrieval_kwargs["anchor_entities_batch"] = [
                work.traj.env.get_top_frontier_entities() for work in works
            ]
            retrieval_kwargs["anchor_boost"] = self.config.retrieve_anchor_boost
        topk = int(self.config.retrieve_topk)
        passages, passage_ner, query_ners = await asyncio.to_thread(
            self.embed_ner_batch_executor.retrieve_ner_encode, queries, topk, **retrieval_kwargs,
        )
        return list(
            await asyncio.gather(
                *[
                    asyncio.to_thread(
                        work.traj.env.apply_expand,
                        query_passages,
                        passage_ner,
                        query_ner.query,
                        query_ner.entities,
                        query_ner.entity_embeddings,
                        query_ner.query_embedding,
                        prune_passage_ids=work.action.arguments.get("prune_passage_ids"),
                        reasoning_note=self._reasoning_note(work),
                        prune_result=prune_result,
                    )
                    for work, query_passages, query_ner, prune_result in zip(
                        works, passages, query_ners, prune_results, strict=True,
                    )
                ]
            )
        )

    def _reasoning_note(self, work: _ToolTurnWork) -> str | None:
        if not self.config.include_reasoning_note_in_history:
            return None
        return extract_reasoning_note(work.segment.segment_text, self.config.max_reasoning_note_chars)

    async def batch_prune(self, works: list[_ToolTurnWork]) -> list[dict[str, Any]]:
        return list(
            await asyncio.gather(
                *[
                    asyncio.to_thread(work.traj.env.prune, work.action.arguments.get("passage_ids"),
                                      reasoning_note=self._reasoning_note(work))
                    for work in works
                ]
            )
        )

    async def batch_answer(self, works: list[_ToolTurnWork]) -> list[dict[str, Any]]:
        return list(
            await asyncio.gather(
                *[
                    asyncio.to_thread(work.traj.env.answer, work.action.arguments.get("final_answer"),
                                      reasoning_note=self._reasoning_note(work))
                    for work in works
                ]
            )
        )

    async def batch_verify(self, works: list[_ToolTurnWork]) -> list[dict[str, Any]]:
        """Per-env verify (no cross-env merge); attach verify segments afterward."""

        async def _one(work: _ToolTurnWork) -> dict[str, Any]:
            result = await work.traj.env.verify(
                llm_client=self.llm_client,
                tokenizer=self.tokenizer,
                sampling_params=self._verify_sampling_params,
                max_response_length=int(self.config.max_response_length),
                request_id=f"{work.traj.generation_request_id()}-verify",
                apply_chat_template_kwargs=self.config.apply_chat_template_kwargs,
                reasoning_note=self._reasoning_note(work),
            )
            token_ids = list(result["token_ids"])
            if token_ids:
                verify_seg = work.traj.begin_verify_turn(
                    policy_step=int(work.segment.policy_step),
                    prompt_ids=list(result["prompt_ids"]),
                    prompt_messages=[{"role": "verify", "content": result["verify_prompt"]}],
                )
                verify_seg.append_assistant_tokens(token_ids)
            return result

        return list(await asyncio.gather(*[_one(work) for work in works]))

    async def _generate_turn(self, active: list[TrajectoryState], *, final_turn: bool = False) -> None:
        async def _gen_one(traj: TrajectoryState) -> None:
            obs = await asyncio.to_thread(
                traj.env.build_policy_observation,
                max_prompt_length=self.config.max_prompt_length,
                tokenizer=self.tokenizer,
                apply_chat_template_kwargs=self.config.apply_chat_template_kwargs,
                final_turn=final_turn,
            )
            messages = list(obs["prompt_messages"])
            prompt_ids = get_prompt_ids(self.tokenizer, messages, **self.config.apply_chat_template_kwargs)
            segment = traj.begin_policy_turn(
                prompt_ids=prompt_ids,
                prompt_messages=messages,
                ppr_anchor_content_ids=list(obs["ppr_anchor_content_ids"]),
                active_passage_hashes=[
                    str(row["passage_hash"])
                    for row in (obs.get("passages") or [])
                    if isinstance(row, dict) and row.get("passage_hash")
                ],
            )

            output = await self.llm_client.generate(
                request_id=traj.generation_request_id(),
                prompt_ids=prompt_ids,
                sampling_params=self._sampling_params,
            )
            segment.append_assistant_tokens(output.token_ids)
            new_ids, _raw_text, segment_text = postprocess_response(
                self.tokenizer,
                segment.response_ids,
                max_length=self.config.max_response_length,
                enable_combined_prune_expand=self.config.enable_combined_prune_expand,
            )
            segment.response_ids = new_ids
            segment.segment_text = segment_text

            think_m = THINK_BODY_RE.search(segment_text)
            thinking = think_m.group(1).strip() if think_m else ""
            search_text = action_search_text(segment_text)
            parsed_actions: list[ParsedAction] = []
            action_m = ACTION_BODY_RE.search(search_text)
            combined = (parse_combined_prune_and_expand(segment_text)
                        if self.config.enable_combined_prune_expand else None)
            if combined is not None:
                prune_ids, query = combined
                parsed_actions = [ParsedAction(
                    name="expand", arguments={"query": query, "prune_passage_ids": prune_ids},
                )]
            elif action_m is not None:
                action = parse_action_payload(action_m.group(1).lower(), action_m.group(2))
                if action is not None:
                    parsed_actions = [action]
            parse_status = "ok" if parsed_actions else "invalid"
            segment.parsed_actions = parsed_actions
            segment.assistant_message = {
                "role": "assistant",
                "generation": segment_text,
                "thinking": thinking,
                "actions": [{"tool": a.name, "arguments": dict(a.arguments)} for a in parsed_actions],
                "parse_status": parse_status,
            }
            parse_log = list(traj.extra_fields.get("generation_parse_log") or [])
            parse_log.append(
                {
                    "assistant_turn": traj.policy_step,
                    "parse_status": parse_status,
                    "has_actions": bool(parsed_actions),
                    "thinking_chars": len(thinking),
                }
            )
            traj.extra_fields["generation_parse_log"] = parse_log
            traj.extra_fields["last_generation_parse"] = parse_log[-1]

        await asyncio.gather(*[_gen_one(traj) for traj in active])

    def _record_tool_result(self, work: _ToolTurnWork, *, final_turn: bool = False) -> None:
        """Write tool outcome onto the policy segment and append ``traj.state_steps``."""
        traj, segment, action = work.traj, work.segment, work.action
        tool_result = work.tool_result or {}
        entry: dict[str, Any] = {
            "tool": action.name,
            "arguments": dict(action.arguments or {}),
            "ok": bool(tool_result.get("ok")),
            "error": tool_result.get("error"),
        }
        if tool_result.get("skipped_final_turn") or tool_result.get("search_skipped_final_turn"):
            entry["skipped_final_turn"] = True
            segment.is_action_valid = False
        if action.name == "verify":
            if tool_result.get("status") is not None:
                entry["status"] = tool_result["status"]
            if tool_result.get("reason") is not None:
                entry["reason"] = tool_result["reason"]

        # Failed prune (NL / unknown / not-in-graph ids) → invalid-action penalty.
        if action.name == "prune" and not entry["ok"]:
            segment.is_action_valid = False
        if tool_result.get("prune_result") is not None:
            entry["prune_result"] = tool_result["prune_result"]
            if not tool_result["prune_result"].get("ok"):
                segment.is_action_valid = False

        assistant_msg = dict(segment.assistant_message or {})
        assistant_msg["is_action_valid"] = bool(segment.is_action_valid)
        segment.assistant_message = assistant_msg

        step: dict[str, Any] = {
            "step": segment.policy_step,
            "prompt_messages": list(segment.prompt_messages),
            "assistant": assistant_msg,
            "tool_results": [entry],
            "ppr_anchor_content_ids": list(segment.ppr_anchor_content_ids),
            "active_passage_hashes": list(segment.active_passage_hashes),
        }
        if final_turn:
            step["final_turn"] = True
        traj.state_steps.append(step)

        if action.name == "answer" and entry["ok"]:
            pred = str(tool_result.get("pred_answer", "")).strip()
            traj.extra_fields["sandgraph_terminal"] = True
            traj.extra_fields["pred_answer"] = pred
            traj.terminate("answer")

    async def _execute_tools_turn(
        self,
        active: list[TrajectoryState],
        allow_retrieval: bool = True,
    ) -> int:
        """One action per traj: batch tools then record results (invalid + valid)."""
        works: list[_ToolTurnWork] = []
        for traj in active:
            segment = traj.current_segment
            if segment is None:
                continue
            if not segment.parsed_actions:
                segment.is_action_valid = False
                segment.parsed_actions = [ParsedAction(name="invalid", arguments={})]
                invalid_result = {
                    "ok": False,
                    "error": INVALID_ACTION_ERROR,
                    "observation": INVALID_ACTION_ERROR,
                }
                traj.env._record_tool_history("invalid", {}, invalid_result)
                works.append(
                    _ToolTurnWork(
                        traj=traj,
                        segment=segment,
                        tool_result=invalid_result,
                    )
                )
                continue
            # Keep only the first parsed action (postprocess already truncates).
            segment.parsed_actions = list(segment.parsed_actions[:1])
            work = _ToolTurnWork(traj=traj, segment=segment)
            if not allow_retrieval and work.action.name in ("expand", "prune", "verify"):
                segment.is_action_valid = False
                tool_name = work.action.name
                query = str(work.action.arguments.get("query") or "").strip()
                args = {"query": query} if (tool_name == "expand" and query) else dict(work.action.arguments or {})
                skip_result = {
                    "ok": False,
                    "new_passage_ids": [],
                    "removed_passage_ids": [],
                    "search_skipped_final_turn": True,
                    "skipped_final_turn": True,
                    "observation": "skipped (final turn)",
                }
                traj.env._record_tool_history(tool_name, args, skip_result,
                                              reasoning_note=self._reasoning_note(work))
                work.tool_result = skip_result
            elif (
                os.getenv("SANDGRAPH_SATIATION_GATING", "0").lower() in ("1", "true", "yes")
                and work.action.name == "expand"
                and traj.env.is_query_satiated(str(work.action.arguments.get("query") or ""))
            ):
                query = str(work.action.arguments.get("query") or "").strip()
                skip_result = {
                    "ok": True,
                    "new_passage_ids": [],
                    "search_skipped_satiated": True,
                    "observation": "skipped: satiated (information saturated / duplicate). Evidence is sufficient, please output <answer> directly.",
                }
                traj.env._record_tool_history(
                    "expand",
                    {"query": query} if query else {},
                    skip_result,
                    reasoning_note=self._reasoning_note(work),
                )
                work.tool_result = skip_result
            works.append(work)

        grouped: dict[str, list[_ToolTurnWork]] = {}
        for work in works:
            if work.tool_result is None:
                grouped.setdefault(work.action.name, []).append(work)

        if grouped:
            expand_works = grouped.get("expand", [])
            prune_works = grouped.get("prune", [])
            answer_works = grouped.get("answer", [])
            verify_works = grouped.get("verify", [])
            
            expand_results, prune_results, answer_results, verify_results = await asyncio.gather(
                self.batch_expand(expand_works),
                self.batch_prune(prune_works),
                self.batch_answer(answer_works),
                self.batch_verify(verify_works),
            )
            for group, results in (
                (expand_works, expand_results),
                (prune_works, prune_results),
                (answer_works, answer_results),
                (verify_works, verify_results),
            ):
                for work, result in zip(group, results, strict=True):
                    work.tool_result = result

        final_turn = not allow_retrieval
        for work in works:
            if work.tool_result is None:
                continue
            self._record_tool_result(work, final_turn=final_turn)
        return len(works)

    def _finalize_outputs(self, trajectories: list[TrajectoryState]) -> list[AgentLoopOutput]:
        """Convert every trajectory's policy-turn segments into a flat ``AgentLoopOutput`` list.

        Pure CPU bookkeeping (history → trajectory dump + segment extras). Keep
        ``traj.env`` alive until ``score_agent_outputs`` finishes GiGPO attach.
        """
        segment_outputs: list[AgentLoopOutput] = []
        for traj in trajectories:
            env = traj.env
            policy_i = 0
            trajectory: list[dict[str, Any]] = []
            for entry in env._tool_call_history:
                tool = entry["tool"]
                assistant = None
                if not entry.get("passive"):
                    assistant = traj.state_steps[policy_i]["assistant"]
                    policy_i += 1
                if tool not in ("expand", "prune", "verify", "answer"):
                    continue
                step: dict[str, Any] = {
                    "tool_call": tool,
                    "arguments": dict(entry["arguments"]),
                    "ok": bool(entry["result"]["ok"]),
                }
                if entry.get("passive"):
                    step["passive"] = True
                else:
                    step["generation"] = assistant["generation"]
                    step["thinking"] = assistant["thinking"]
                result = entry["result"]
                if result.get("skipped_final_turn") or result.get("search_skipped_final_turn"):
                    step["skipped_final_turn"] = True
                if result.get("prune_result") is not None:
                    step["prune_result"] = result["prune_result"]
                if tool == "verify":
                    status = str(result.get("status") or "").strip()
                    if status:
                        step["status"] = status
                elif tool == "expand":
                    outcome = str(result.get("retrieval_outcome") or "").strip()
                    if outcome:
                        step["retrieval_outcome"] = outcome
                    new_ids = list(result["new_passage_ids"])
                    step["new_passage_ids"] = new_ids
                    step["retrieval_passage_count"] = len(new_ids)
                    step["retrieval_passage_texts"] = [
                        env.hash_id_to_text[env._stable_id_to_hash[pid]] for pid in new_ids
                    ]
                elif tool == "prune" and result.get("ok"):
                    step["removed_passage_ids"] = list(result["removed_passage_ids"])
                trajectory.append(step)

            if traj.extra_fields.get("sandgraph_terminal"):
                traj.extra_fields["pred_answer"] = str(
                    traj.extra_fields.get("pred_answer") or ""
                ).strip()
            else:
                if not traj.extra_fields.get("loop_exit_reason"):
                    traj.extra_fields["loop_exit_reason"] = "no_answer"
                traj.extra_fields["pred_answer"] = ""

            traj.extra_fields.update(
                {
                    "sandgraph_trajectory": trajectory,
                    "retrieved_passages": [
                        env.hash_id_to_text[h] for h in env.passage_hashes
                    ],
                    "sandgraph_question_entities": list(
                        env._query_ner_by_query[env._active_query_ner_key].entities
                    ),
                    "sandgraph_state_steps": list(traj.state_steps),
                    "final_active_passage_hashes": list(env.passage_hashes),
                    "uid": traj.uid,
                    "session_id": traj.session_id,
                    "index": traj.index,
                    "global_steps": traj.global_steps,
                    "validate": traj.validate,
                    "raw_prompt": traj.raw_prompt,
                    "reward_model": traj.reward_model,
                    "data_source": traj.data_source,
                }
            )

            for segment in traj.turn_segments:
                if not segment.response_ids:
                    continue
                segment_outputs.append(
                    AgentLoopOutput(
                        prompt_ids=segment.prompt_ids,
                        response_ids=segment.response_ids,
                        response_mask=[1] * len(segment.response_ids),
                        multi_modal_data={},
                        mm_processor_kwargs={},
                        response_logprobs=None,
                        num_turns=traj.policy_step,
                        metrics={},
                        extra_fields={
                            **traj.extra_fields,
                            "sandgraph_policy_step": segment.policy_step,
                            "sandgraph_segment_kind": segment.segment_kind,
                            "is_action_valid": bool(segment.is_action_valid),
                        },
                    )
                )
        return segment_outputs

    async def score_agent_outputs(
        self,
        segment_outputs: list[AgentLoopOutput],
        trajectories: list[TrajectoryState],
        adv_estimator: Any = "gpgpo",
    ) -> None:
        """Score each trajectory once via RewardLoopWorker; optionally attach GiGPO Ã.

        ``trajectories`` must still hold live ``env`` so process φ can read graph
        stores. Envs are released before returning.
        """
        traj_by_key: dict[tuple[str, int, int], TrajectoryState] = {
            (str(t.uid), int(t.session_id), int(t.index)): t for t in trajectories
        }

        workers = self.reward_loop_worker_handles
        if not workers:
            for traj in trajectories:
                traj.env = None
            return

        segments_by_traj: dict[tuple[str, int, int], list[AgentLoopOutput]] = defaultdict(list)
        for segment_output in segment_outputs:
            extra = segment_output.extra_fields
            key = (str(extra.get("uid", "")), int(extra.get("session_id", 0)), int(extra.get("index", 0)))
            segments_by_traj[key].append(segment_output)

        traj_keys = list(segments_by_traj.keys())
        traj_list = [segments_by_traj[k] for k in traj_keys]
        score_requests = []
        for traj_segments in traj_list:
            so = traj_segments[0]
            extra = so.extra_fields
            prompts = torch.tensor(so.prompt_ids, dtype=torch.int64).unsqueeze(0)
            responses = torch.tensor(so.response_ids, dtype=torch.int64).unsqueeze(0)
            input_ids = torch.cat([prompts, responses], dim=1)
            attention_mask = torch.ones_like(input_ids, dtype=torch.int64)
            score_requests.append(
                random.choice(workers).compute_score.remote(
                    DataProto(
                        batch=TensorDict(
                            {
                                "prompts": prompts,
                                "responses": responses,
                                "attention_mask": attention_mask,
                                "input_ids": input_ids,
                                "position_ids": attention_mask.cumsum(dim=-1) - 1,
                            },
                            batch_size=1,
                        ),
                        non_tensor_batch={
                            "data_source": np.array([str(extra.get("data_source", ""))], dtype=object),
                            "reward_model": np.array([extra.get("reward_model")], dtype=object),
                            "raw_prompt": np.array([extra.get("raw_prompt")], dtype=object),
                            "tool_extra_fields": np.array([extra], dtype=object),
                            "__num_turns__": np.array([so.num_turns], dtype=np.int32),
                        },
                    )
                )
            )
        results = await asyncio.gather(*score_requests)
        for traj_segments, result in zip(traj_list, results, strict=True):
            score = float(result["reward_score"])
            reward_extra = dict(result.get("reward_extra_info") or {})
            for segment_output in traj_segments:
                segment_output.reward_score = score
                segment_output.extra_fields["reward_extra_info"] = dict(reward_extra)

        if adv_estimator in ("gpgpo", "gigpo"):
            from recipe.sandgraph.config import get_sandgraph_config
            from recipe.sandgraph.step_advantage import calculate_gigpo_step_advantages_for_prompt_group

            active_cfg = get_sandgraph_config()
            if (
                adv_estimator == "gpgpo"
                and str(getattr(active_cfg, "step_reward_mode", "")).strip().lower() == "logprob_ig"
            ):
                await self._compute_logprob_ig_for_trajectories(
                    trajectories=trajectories,
                    segments_by_traj=segments_by_traj,
                )

            segments_by_uid: dict[str, list[list[AgentLoopOutput]]] = defaultdict(list)
            envs_by_uid: dict[str, list[Any]] = defaultdict(list)
            for key in sorted(traj_keys):
                uid = key[0]
                segments_by_uid[uid].append(segments_by_traj[key])
                envs_by_uid[uid].append(traj_by_key[key].env)
            include_process = adv_estimator == "gpgpo"
            for uid, traj_segments_list in segments_by_uid.items():
                calculate_gigpo_step_advantages_for_prompt_group(
                    traj_segments_list,
                    envs=envs_by_uid[uid],
                    include_process_reward=include_process,
                )

        for traj in trajectories:
            traj.env = None

    async def _compute_logprob_ig_for_trajectories(
        self,
        trajectories: list[TrajectoryState],
        segments_by_traj: dict[tuple[str, int, int], list[AgentLoopOutput]],
    ) -> None:
        """Compute teacher-forced GT logprob information gain Δlog π(y* | G_t) across steps."""
        from recipe.sandgraph.step_advantage import _extract_gt_candidates

        sem = asyncio.Semaphore(128)
        head_text = "<reasoning>\nNow there is enough information to answer the question.\n</reasoning>\n<answer>"
        suffix_text = " </answer>"
        head_ids = list(self.tokenizer.encode(head_text, add_special_tokens=False))
        suffix_ids = list(self.tokenizer.encode(suffix_text, add_special_tokens=False))
        max_len = int(self.config.max_prompt_length) + int(self.config.max_response_length)

        async def _eval_snapshot(req_id: str, prompt_messages: list[dict[str, Any]], gt_ids: list[int]) -> float:
            if not prompt_messages or not gt_ids:
                return 0.0
            try:
                p_ids = get_prompt_ids(
                    self.tokenizer, list(prompt_messages), **self.config.apply_chat_template_kwargs
                )
            except Exception:
                logger.exception("SandGraph logprob_ig prompt tokenize failed")
                return 0.0
            full_ids = list(p_ids) + head_ids + gt_ids + suffix_ids
            gt_start = len(p_ids) + len(head_ids)
            gt_end = gt_start + len(gt_ids)
            if gt_end <= gt_start or len(full_ids) > max_len:
                return 0.0
            async with sem:
                try:
                    output = await self.llm_client.generate(
                        request_id=req_id,
                        prompt_ids=full_ids,
                        sampling_params={
                            "max_tokens": 1,
                            "temperature": 1.0,
                            "prompt_logprobs": 0,
                        },
                    )
                except Exception:
                    logger.exception("SandGraph logprob_ig vLLM generate failed")
                    return 0.0
            raw = list((getattr(output, "extra_fields", None) or {}).get("prompt_logprobs") or [])
            logprobs: list[float] = []
            for item in raw:
                if item is None:
                    logprobs.append(0.0)
                elif isinstance(item, (list, tuple)):
                    logprobs.append(float(item[0]) if item else 0.0)
                else:
                    logprobs.append(float(item))
            if len(logprobs) < gt_end:
                return 0.0
            return _mean_gt_prompt_logprob(logprobs, gt_start, gt_end)

        async def _score_traj(traj: TrajectoryState) -> None:
            if traj.validate or not traj.state_steps:
                return
            gt_cands = _extract_gt_candidates(traj.extra_fields)
            if not gt_cands:
                return
            gt_str = gt_cands[0].strip()
            if not gt_str:
                return
            gt_ids = list(self.tokenizer.encode(" " + gt_str, add_special_tokens=False))
            if not gt_ids:
                return

            states = sorted(traj.state_steps, key=lambda s: int(s["step"]))
            n_states = len(states)
            # Build snapshot messages for each state s_0 .. s_{n-1} plus optional post-final state.
            snapshots: list[list[dict[str, Any]]] = [list(s.get("prompt_messages") or []) for s in states]
            last_tools = [tr.get("tool") for tr in (states[-1].get("tool_results") or [])]
            if "answer" not in last_tools and traj.env is not None:
                try:
                    final_obs = await asyncio.to_thread(
                        traj.env.build_policy_observation,
                        max_prompt_length=self.config.max_prompt_length,
                        tokenizer=self.tokenizer,
                        apply_chat_template_kwargs=self.config.apply_chat_template_kwargs,
                        final_turn=True,
                    )
                    snapshots.append(list(final_obs.get("prompt_messages") or []))
                except Exception:
                    snapshots.append(list(snapshots[-1]))
            else:
                snapshots.append(list(snapshots[-1]))

            # Deduplicate identical graph states within the trajectory so no-op steps cost 0 RPCs.
            hash_keys: list[tuple[str, ...]] = [
                tuple(str(x) for x in (s.get("active_passage_hashes") or []))
                for s in states
            ]
            if "answer" in last_tools:
                hash_keys.append(hash_keys[-1])
            else:
                hash_keys.append(tuple(str(x) for x in (traj.extra_fields.get("final_active_passage_hashes") or [])))

            unique_snaps: dict[tuple[str, ...], list[dict[str, Any]]] = {}
            for hk, snap in zip(hash_keys, snapshots, strict=True):
                if hk not in unique_snaps:
                    unique_snaps[hk] = snap

            hk_list = list(unique_snaps.keys())
            vals = await asyncio.gather(
                *[
                    _eval_snapshot(f"{traj.request_id}:lpig{idx}", unique_snaps[hk], gt_ids)
                    for idx, hk in enumerate(hk_list)
                ]
            )
            val_by_hk = dict(zip(hk_list, vals, strict=True))

            gains_by_step: dict[int, float] = {}
            values_by_step: dict[int, float] = {}
            for idx, state in enumerate(states):
                ps = int(state["step"])
                v_before = float(val_by_hk[hash_keys[idx]])
                v_after = float(val_by_hk[hash_keys[idx + 1]])
                values_by_step[ps] = v_before
                gains_by_step[ps] = v_after - v_before

            traj.extra_fields["sandgraph_logprob_values"] = values_by_step
            traj.extra_fields["sandgraph_logprob_gains"] = gains_by_step
            t_key = (str(traj.uid), int(traj.session_id), int(traj.index))
            for seg_out in segments_by_traj.get(t_key, []):
                seg_out.extra_fields["sandgraph_logprob_values"] = values_by_step
                seg_out.extra_fields["sandgraph_logprob_gains"] = gains_by_step

        await asyncio.gather(*[_score_traj(t) for t in trajectories])

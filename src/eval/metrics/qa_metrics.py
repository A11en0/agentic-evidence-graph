"""QA evaluation metrics aligned with Search-R1 EM/F1 and LinearRAG / GraphRAG-Bench LLM judges.

Structure:

1. **Single-sample primitives** — ``sample_em``, ``sample_token_f1``, and LLM helpers that take
   one example (plus a shared OpenAI client).
2. **One row** — ``compute_metrics_for_sample`` builds the full metric dict for a single index.
3. **Batch** — :func:`compute_per_sample_metrics` maps over all indices with
   :class:`concurrent.futures.ThreadPoolExecutor` (optional tqdm bar); :func:`aggregate_eval_metrics` reduces rows to
   means for ``metrics.json``; :func:`compute_eval_metrics` is a thin wrapper around those two.

Rule-based: EM, F1 (token-level), TPQ, and retrieval metrics on the passage bag vs gold
``evidence`` (hard/soft retrieval recall & precision, ``retrieval_f1`` = harmonic mean of soft pair,
``asr@rr1`` = mean EM when ``retrieval_recall == 1.0``; ``p_rr1`` = fraction of those samples).
Adapters fill ``retrieved_passages`` (Search-R1: search union; SandGraph: final working
graph; dense: top-k).
Optional LLM: gpt_acc, context_relevance, evidence_recall (pass ``--use_llm_metrics`` to online evaluate).
"""

from __future__ import annotations


import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from src.common.env import eval_llm_base_url, eval_llm_model_id
from src.common.llm import OpenAILLMClient
from src.eval.metrics.retrieval_metrics import compute_sample_retrieval_metrics
from src.eval.metrics.search_r1_em import compute_answer_f1, em_check

logger = logging.getLogger(__name__)

_GPT_ACC_PROMPT = (
    "Please evaluate if the generated answer is correct by comparing "
    "it with the gold answer. If the generated answer semantically "
    "matches the gold answer, respond 'correct'. Otherwise respond "
    "'incorrect'.\n\n"
    "Generated answer: {pred}\n"
    "Gold answer: {gt}\n\n"
    "Respond with ONLY 'correct' or 'incorrect'."
)

_CONTEXT_RELEVANCE_PROMPT = (
    "Given the question and a retrieved passage, rate the relevance "
    "of the passage to answering the question.\n"
    "Score 0: The passage is irrelevant.\n"
    "Score 1: The passage is partially relevant.\n"
    "Score 2: The passage is highly relevant.\n\n"
    "Question: {question}\n"
    "Passage: {passage}\n\n"
    "Respond with ONLY the score: 0, 1, or 2."
)

_EVIDENCE_RECALL_PROMPT = (
    "Given the retrieved context and an evidence sentence, determine "
    "if the evidence can be attributed to (is supported by) the context.\n\n"
    "Context:\n{context}\n\n"
    "Evidence: {evidence}\n\n"
    "Respond with ONLY 'yes' or 'no'."
)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def sample_em(prediction: str, ground_truth: str | list[str]) -> float:
    """Exact match score for one pair (0.0 or 1.0, Search-R1 ``em_check`` over aliases)."""
    return float(em_check(prediction, ground_truth))


def sample_token_f1(prediction: str, ground_truth: str | list[str]) -> float:
    """Answer token-F1 in [0, 1]; HotpotQA / AutoRefine / ReSearch formula (max over golds)."""
    return float(compute_answer_f1(prediction, ground_truth))


def _llm_judge(eval_llm: OpenAILLMClient, prompt: str) -> str:
    return eval_llm.infer(
        [{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=64,
    )


def sample_gpt_acc(
    eval_llm: OpenAILLMClient,
    prediction: str,
    ground_truth: str | list[str],
) -> float:
    """GPT-ACC for one pair: 1.0 if LLM says correct, else 0.0."""
    if isinstance(ground_truth, list):
        gt_text = " | ".join(str(x) for x in ground_truth)
    else:
        gt_text = str(ground_truth)
    try:
        result = _llm_judge(eval_llm, _GPT_ACC_PROMPT.format(pred=prediction, gt=gt_text))
        r = result.lower().strip()
        if r == "correct" or (r.startswith("correct") and "incorrect" not in r):
            return 1.0
        return 0.0
    except Exception as e:
        logger.warning("GPT-ACC call failed: %s", e)
        return 0.0


def _context_score_from_response(result: str) -> int:
    for ch in result:
        if ch in "012":
            return int(ch)
    return 0


def sample_context_relevance(
    eval_llm: OpenAILLMClient,
    question: str,
    passages: list[str],
) -> float:
    """GraphRAG-Bench style: mean chunk score in {0,1,2} normalized to [0, 1] for this sample."""
    if not passages:
        return 0.0
    scores: list[int] = []
    for passage in passages:
        passage = passage[:20000]
        try:
            result = _llm_judge(
                eval_llm,
                _CONTEXT_RELEVANCE_PROMPT.format(question=question, passage=passage),
            )
            scores.append(_context_score_from_response(result))
        except Exception as e:
            logger.warning("Context relevance call failed: %s", e)
            scores.append(0)
    return sum(scores) / (len(scores) * 2)


def sample_evidence_recall(
    eval_llm: OpenAILLMClient,
    context_chunks: list[str],
    evidence_sentences: list[str],
) -> float:
    """Fraction of evidence sentences supported by joined context for this sample."""
    if not evidence_sentences:
        return 1.0
    ctx_joined = "\n".join(context_chunks)[:20000]
    hits = 0.0
    for sent in evidence_sentences:
        try:
            result = _llm_judge(
                eval_llm,
                _EVIDENCE_RECALL_PROMPT.format(context=ctx_joined, evidence=sent),
            )
            hits += 1.0 if "yes" in result.lower() else 0.0
        except Exception as e:
            logger.warning("Evidence recall call failed: %s", e)
    return hits / len(evidence_sentences)


def _get_eval_llm_client(*, model: str | None = None) -> OpenAILLMClient:
    return OpenAILLMClient(
        model=model or eval_llm_model_id(),
        base_url=eval_llm_base_url(),
        max_tokens=64,
    )


def compute_metrics_for_sample(
    index: int,
    *,
    predictions: list[str],
    ground_truths: list[str] | list[str | list[str]],
    execution_times: list[float] | None,
    times_aligned: bool,
    use_llm_metrics: bool,
    eval_llm: OpenAILLMClient | None,
    questions: list[str] | None,
    contexts: list[list[str]] | None,
    evidence: list[list[str]] | None,
    n: int,
) -> dict[str, Any]:
    """Build the metric dict for sample ``index`` (rule-based; LLM keys if client is set)."""
    pred = predictions[index]
    gold = ground_truths[index]
    row: dict[str, Any] = {
        "em": sample_em(pred, gold),
        "f1": sample_token_f1(pred, gold),
    }
    # if times_aligned and execution_times is not None:
    #     row["elapsed_sec"] = float(execution_times[index])

    if (
        contexts
        and evidence
        and len(contexts) == n
        and len(evidence) == n
    ):
        row.update(
            compute_sample_retrieval_metrics(
                contexts[index],
                evidence[index],
            )
        )

    if not use_llm_metrics or eval_llm is None:
        return row

    row["gpt_acc"] = sample_gpt_acc(eval_llm, pred, gold)

    if (
        questions
        and contexts
        and len(questions) == n
        and len(contexts) == n
    ):
        row["context_relevance"] = sample_context_relevance(
            eval_llm, questions[index], contexts[index]
        )

    if (
        contexts
        and evidence
        and len(contexts) == n
        and len(evidence) == n
    ):
        row["evidence_recall"] = sample_evidence_recall(
            eval_llm, contexts[index], evidence[index]
        )

    return row


def compute_per_sample_metrics(
    predictions: list[str],
    ground_truths: list[str] | list[str | list[str]],
    *,
    use_llm_metrics: bool = False,
    execution_times: list[float] | None = None,
    questions: list[str] | None = None,
    contexts: list[list[str]] | None = None,
    evidence: list[list[str]] | None = None,
    eval_llm: OpenAILLMClient | None = None,
    llm_model: str | None = None,
    max_workers: int = 4,
    show_progress: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate every sample; returns one metric dict per prediction (order preserved).

    Rule-based ``em`` / ``f1`` are always present. When ``contexts`` and ``evidence`` align with
    ``predictions``, five retrieval keys (hard + soft recall/precision, ``retrieval_f1``) are added
    on the provided passage bag (Search-R1: search union; SandGraph: final working graph; dense: top-k).
    ``elapsed_sec`` is set when ``execution_times`` is non-``None`` and has the same length.

    When ``use_llm_metrics`` is True, attempts OpenAI calls; if the client cannot be created,
    only rule-based keys are returned. LLM keys per row: ``gpt_acc``, and when shapes match,
    ``context_relevance`` and ``evidence_recall``.

    Parallelism: one thread per sample index (up to ``max_workers``); within a sample, LLM
    calls for context / evidence are sequential.

    When ``show_progress`` is True and ``tqdm`` is installed, shows a tqdm bar over samples.
    """
    n = len(predictions)
    if n != len(ground_truths):
        raise ValueError("predictions and ground_truths must have the same length")

    times_aligned = execution_times is not None and len(execution_times) == n

    eval_client: OpenAILLMClient | None = eval_llm
    if use_llm_metrics and eval_client is None:
        try:
            eval_client = _get_eval_llm_client(model=llm_model)
        except Exception as e:
            logger.warning("Skipping LLM metrics (no eval client): %s", e)

    def _work(i: int) -> dict[str, Any]:
        return compute_metrics_for_sample(
            i,
            predictions=predictions,
            ground_truths=ground_truths,
            execution_times=execution_times,
            times_aligned=times_aligned,
            use_llm_metrics=use_llm_metrics,
            eval_llm=eval_client,
            questions=questions,
            contexts=contexts,
            evidence=evidence,
            n=n,
        )

    if n == 0:
        return []
    if max_workers < 1:
        max_workers = 1
    workers = min(max_workers, n)
    if show_progress:
        try:
            from tqdm.contrib.concurrent import thread_map

            return list(thread_map(_work, range(n), max_workers=workers, desc="Eval metrics"))
        except ImportError:
            logger.debug("show_progress requested but tqdm is not installed; running without bar")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_work, range(n)))


def aggregate_eval_metrics(
    per_sample: list[dict[str, Any]],
    execution_times: list[float] | None = None,
) -> dict[str, float]:
    """Reduce :func:`compute_per_sample_metrics` rows to batch means (for ``metrics.json``)."""
    if not per_sample:
        return {"em": 0.0, "f1": 0.0}

    out: dict[str, float] = {
        "em": _mean([float(r["em"]) for r in per_sample]),
        "f1": _mean([float(r["f1"]) for r in per_sample]),
    }
    if execution_times:
        out["tpq"] = compute_tpq(execution_times)

    if any(k.startswith("retrieval_") for r in per_sample for k in r):
        from src.eval.metrics.retrieval_metrics import mean_retrieval_metrics

        out.update(mean_retrieval_metrics(per_sample))

    if any("gpt_acc" in r for r in per_sample):
        out["gpt_acc"] = _mean([float(r["gpt_acc"]) for r in per_sample])
    if any("context_relevance" in r for r in per_sample):
        out["context_relevance"] = _mean([float(r["context_relevance"]) for r in per_sample])
    if any("evidence_recall" in r for r in per_sample):
        out["evidence_recall"] = _mean([float(r["evidence_recall"]) for r in per_sample])

    return out


def compute_tpq(execution_times: list[float]) -> float:
    """Time per query: mean wall time in seconds."""
    if not execution_times:
        raise ValueError("execution_times must be non-empty for TPQ")
    return _mean(execution_times)


def compute_eval_metrics(
    *,
    predictions: list[str],
    ground_truths: list[str] | list[str | list[str]],
    use_llm_metrics: bool = False,
    execution_times: list[float] | None = None,
    questions: list[str] | None = None,
    contexts: list[list[str]] | None = None,
    evidence: list[list[str]] | None = None,
    eval_llm: OpenAILLMClient | None = None,
    llm_model: str | None = None,
    max_workers: int = 4,
    show_progress: bool = False,
) -> dict[str, float]:
    """Aggregate eval metrics (means over :func:`compute_per_sample_metrics`)."""
    per = compute_per_sample_metrics(
        predictions,
        ground_truths,
        use_llm_metrics=use_llm_metrics,
        execution_times=execution_times,
        questions=questions,
        contexts=contexts,
        evidence=evidence,
        eval_llm=eval_llm,
        llm_model=llm_model,
        max_workers=max_workers,
        show_progress=show_progress,
    )
    return aggregate_eval_metrics(per, execution_times=execution_times)

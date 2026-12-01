"""OpenAI-compatible chat + completions client (vLLM / OpenAI / LiteLLM)."""

from __future__ import annotations

import logging
import httpx
import re
from typing import Any, Protocol
from openai import OpenAI

from src.common.env import (
    llm_base_url,
    llm_chat_extra_body,
    llm_enable_thinking_from_env,
    openai_api_key,
)

logger = logging.getLogger(__name__)


def strip_thinking_content(text: str | None) -> str:
    """Remove Qwen-style chain-of-thought blocks from assistant text."""
    if not text:
        return ""
    return re.sub(
        r"<think>.*?</think>\s*",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()


def is_context_length_error(exc: BaseException) -> bool:
    """True for vLLM/OpenAI errors when prompt (+ max_tokens) exceeds max_model_len."""
    text = str(exc).lower()
    markers = (
        "maximum context length",
        "max context length",
        "context length",
        "context_length_exceeded",
        "max_model_len",
        "input tokens",
        "too large",
    )
    if not any(m in text for m in markers):
        return False
    # Prefer explicit context/token budget failures; avoid catching unrelated 400s.
    return any(
        m in text
        for m in (
            "maximum context length",
            "max context length",
            "context_length_exceeded",
            "max_model_len",
            "max_tokens",
            "max_completion_tokens",
            "input tokens",
        )
    )


def _resolve_enable_thinking(enable_thinking: bool | None) -> bool:
    """Default off; ``LLM_ENABLE_THINKING=true`` or explicit ``True`` turns on."""
    if enable_thinking is not None:
        return bool(enable_thinking)
    return llm_enable_thinking_from_env(default=False)


class LLMService(Protocol):
    """Minimal chat surface used by LinearRAG-style ``infer(messages)`` callers."""

    def infer(self, messages: list[dict[str, Any]], **kwargs: Any) -> str: ...


class OpenAILLMClient:
    """OpenAI-compatible client: chat for single-turn and step-independent eval."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 2000,
        top_p: float | None = None,
        enable_thinking: bool | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._top_p = top_p
        self.tokenizer = tokenizer
        enable_thinking = _resolve_enable_thinking(enable_thinking)
        self._extra_body: dict[str, Any] = llm_chat_extra_body(
            model, enable_thinking=enable_thinking
        )
        logger.info(
            "OpenAILLMClient model=%s enable_thinking=%s extra_body=%s tokenizer=%s",
            model,
            enable_thinking,
            self._extra_body,
            type(tokenizer).__name__ if tokenizer is not None else None,
        )

        key = api_key if api_key is not None else openai_api_key(require=True)
        base = base_url if base_url is not None else llm_base_url()

        http_client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=min(30.0, timeout)),
            trust_env=True,
        )
        client_kwargs: dict[str, Any] = {"base_url": base, "api_key": key, "http_client": http_client}
        self._client = OpenAI(**client_kwargs)

        self.llm_config: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": enable_thinking,
        }

    def get_response(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """OpenAI chat completion; preserves ``message.content`` (CoT) when stripping is disabled."""
        req_temperature = self._temperature if temperature is None else temperature
        req_max_tokens = self._max_tokens if max_tokens is None else max_tokens
        req_top_p = self._top_p if top_p is None else top_p

        req: dict[str, Any] = {
            "messages": messages,
            "model": model if model is not None else self._model,
            "temperature": req_temperature,
            "max_tokens": req_max_tokens,
        }
        if req_top_p is not None:
            req["top_p"] = req_top_p

        if self._extra_body is not None:
            merged_extra_body = dict(self._extra_body)
            if "extra_body" in kwargs and isinstance(kwargs["extra_body"], dict):
                merged_extra_body.update(kwargs.pop("extra_body"))
            req["extra_body"] = merged_extra_body
        elif "extra_body" in kwargs:
            req["extra_body"] = kwargs.pop("extra_body")
        req.update(kwargs)
        resp = self._client.chat.completions.create(**req)
        # if getattr(resp, "choices", None):
        #     for choice in resp.choices:
        #         msg = choice.message
        #         if msg is not None and getattr(msg, "content", None):
        #             msg.content = strip_thinking_content(msg.content)
        return resp

    def infer(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        """Return assistant text (LinearRAG ``LLM_Model.infer`` compatibility)."""
        resp = self.get_response(messages, **kwargs)
        return (resp.choices[0].message.content or "").strip()
        # return strip_thinking_content(resp.choices[0].message.content)

    def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: list[str] | str | None = None,
        **kwargs: Any,
    ) -> str:
        """Raw-prompt completion (no chat re-template).

        Use after one-shot ``apply_chat_template`` + flat observation append so multi-turn
        matches training / official Search-R1 ``infer.py`` (assistant-slot continuation).
        """
        req_temperature = self._temperature if temperature is None else temperature
        req_max_tokens = self._max_tokens if max_tokens is None else max_tokens
        req_top_p = self._top_p if top_p is None else top_p

        req: dict[str, Any] = {
            "prompt": prompt,
            "model": model if model is not None else self._model,
            "temperature": req_temperature,
            "max_tokens": req_max_tokens,
        }
        if req_top_p is not None:
            req["top_p"] = req_top_p
        if stop is not None:
            req["stop"] = stop
        # Do not forward chat_template_kwargs: prompt is already templated.
        if "extra_body" in kwargs:
            req["extra_body"] = kwargs.pop("extra_body")
        req.update(kwargs)
        resp = self._client.completions.create(**req)
        text = resp.choices[0].text if getattr(resp, "choices", None) else ""
        return (text or "")


# Backward-compatible name used by LinearRAG config / docs.
LLM_Model = OpenAILLMClient

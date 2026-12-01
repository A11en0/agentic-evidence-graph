"""Process-environment helpers for SandGraph HTTP / LLM / embedding URLs.

Values come from the process environment (e.g. ``train_grpo.sh`` / launch scripts).
There is no project ``.env`` loader.
"""

from __future__ import annotations

import os
import urllib.request
from typing import Any

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def openai_api_key(*, require: bool = False) -> str | None:
    key = os.environ.get("OPENAI_API_KEY")
    if require and not key:
        raise RuntimeError("OPENAI_API_KEY is not set (required for this client).")
    return key


def llm_base_url() -> str | None:
    return os.environ.get("OPENAI_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")


def llm_enable_thinking_from_env(*, default: bool = False) -> bool:
    """Parse ``LLM_ENABLE_THINKING`` (``true`` / ``false``)."""
    flag = os.environ.get("LLM_ENABLE_THINKING", "").strip().lower()
    if flag == "false":
        return False
    if flag == "true":
        return True
    return default


def llm_chat_extra_body(
    model: str, *, enable_thinking: bool | None = None
) -> dict[str, Any]:
    """Build chat ``extra_body`` for thinking on/off."""
    enabled = (
        bool(enable_thinking)
        if enable_thinking is not None
        else llm_enable_thinking_from_env(default=False)
    )
    model_l = model.lower().replace("_", "-")
    if "deepseek" in model_l:
        return {"thinking": {"type": "enabled" if enabled else "disabled"}}
    return {"chat_template_kwargs": {"enable_thinking": enabled}}


def eval_llm_base_url() -> str | None:
    """Base URL for eval / judge chat (``EVAL_OPENAI_BASE_URL``, else inference URL)."""
    return os.environ.get("EVAL_OPENAI_BASE_URL") or llm_base_url()


def eval_llm_model_id(*, default: str = "gpt-4o-mini") -> str:
    """Eval judge model id (``EVAL_LLM_MODEL``, else ``LLM_MODEL``)."""
    for key in ("EVAL_LLM_MODEL", "LLM_MODEL"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return default


def embedding_base_url() -> str | None:
    return (
        os.environ.get("OPENAI_EMBEDDING_BASE_URL")
        or os.environ.get("EMBEDDING_BINDING_HOST")
        or os.environ.get("OPENAI_BASE_URL")
    )


def _rebuild_base_url(
    existing: str | None,
    *,
    default_host: str,
    default_port: int,
    host: str | None = None,
    port: int | None = None,
) -> str:
    from urllib.parse import urlparse

    parsed = urlparse(existing or f"http://{default_host}:{default_port}/v1")
    hostname = (host if host is not None else parsed.hostname or default_host).strip()
    resolved_port = port if port is not None else (parsed.port or default_port)
    return f"http://{hostname}:{resolved_port}/v1"


def apply_llm_port_override(port: int | None) -> None:
    """Set LLM vLLM port; keep host from existing env (default 127.0.0.1)."""
    if port is None:
        return
    existing = eval_llm_base_url() or llm_base_url()
    base = _rebuild_base_url(
        existing, default_host="127.0.0.1", default_port=26002, port=port
    )
    os.environ["OPENAI_BASE_URL"] = base
    os.environ["OPENAI_LLM_BASE_URL"] = base
    os.environ["EVAL_OPENAI_BASE_URL"] = base


def apply_llm_host_override(host: str | None) -> None:
    """Point LLM client at another host; keep port from env / ``--llm-port`` (default 26002)."""
    if not host or not str(host).strip():
        return
    existing = eval_llm_base_url() or llm_base_url()
    hostname = str(host).strip()
    base = _rebuild_base_url(
        existing, default_host="127.0.0.1", default_port=26002, host=hostname
    )
    os.environ["OPENAI_BASE_URL"] = base
    os.environ["OPENAI_LLM_BASE_URL"] = base
    os.environ["EVAL_OPENAI_BASE_URL"] = base
    _append_no_proxy(hostname)


def apply_embedding_port_override(port: int | None) -> None:
    """Set embedding vLLM port; keep host from existing env (default 127.0.0.1)."""
    if port is None:
        return
    from urllib.parse import urlparse

    existing = embedding_base_url()
    base = _rebuild_base_url(
        existing, default_host="127.0.0.1", default_port=26000, port=port
    )
    os.environ["OPENAI_EMBEDDING_BASE_URL"] = base
    os.environ["EMBEDDING_BINDING_HOST"] = base
    host = urlparse(base).hostname
    if host:
        _append_no_proxy(host)


def apply_embedding_host_override(host: str | None) -> None:
    """Point embedding client at another host; keep port from env (default 26000)."""
    if not host or not str(host).strip():
        return

    existing = embedding_base_url()
    hostname = str(host).strip()
    base = _rebuild_base_url(
        existing, default_host="127.0.0.1", default_port=26000, host=hostname
    )
    os.environ["OPENAI_EMBEDDING_BASE_URL"] = base
    os.environ["EMBEDDING_BINDING_HOST"] = base
    _append_no_proxy(hostname)


def _append_no_proxy(*hosts: str) -> None:
    """Bypass HTTP(S)_PROXY for embedding / local services (SSH tunnel safe)."""
    entries = [
        p.strip()
        for p in (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").split(",")
        if p.strip()
    ]
    for host in hosts:
        host = str(host).strip()
        if host and host not in entries:
            entries.append(host)
    for fixed in ("localhost", "127.0.0.1"):
        if fixed not in entries:
            entries.append(fixed)
    joined = ",".join(entries)
    os.environ["NO_PROXY"] = joined
    os.environ["no_proxy"] = joined


def ensure_direct_embedding_route() -> None:
    """Ensure embedding HTTP calls do not go through SSH ``HTTP_PROXY``."""
    from urllib.parse import urlparse

    base = embedding_base_url()
    if not base:
        _append_no_proxy("localhost", "127.0.0.1")
        return
    host = urlparse(base).hostname
    if host:
        _append_no_proxy(host)


def direct_urlopen(
    url: str,
    *,
    data: bytes | None = None,
    timeout: float = 30.0,
    headers: dict[str, str] | None = None,
    method: str | None = None,
) -> Any:
    """Open a cluster-local HTTP URL without inheriting http(s)_proxy."""
    req = urllib.request.Request(url, data=data, method=method)
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    return _DIRECT_OPENER.open(req, timeout=timeout)


def retrieve_url() -> str:
    """Search-R1 / SandGraph ``POST /retrieve`` URL. Empty if unset."""
    return (
        os.environ.get("SEARCH_R1_RETRIEVER_URL")
        or os.environ.get("SANDGRAPH_RETRIEVE_URL")
        or ""
    ).strip()


def require_retrieve_url() -> str:
    url = retrieve_url()
    if not url:
        raise RuntimeError(
            "SEARCH_R1_RETRIEVER_URL (or SANDGRAPH_RETRIEVE_URL) is required. "
            "Export it in train_grpo.sh / launch scripts (e.g. http://127.0.0.1:8010/retrieve)."
        )
    return url


def ner_http_url() -> str:
    return (os.environ.get("SANDGRAPH_NER_HTTP_URL") or "").strip().rstrip("/")


def require_ner_http_url() -> str:
    url = ner_http_url()
    if not url:
        raise RuntimeError(
            "SANDGRAPH_NER_HTTP_URL is required. "
            "Export it in train_grpo.sh / launch scripts (e.g. http://127.0.0.1:45001)."
        )
    return url


def require_embedding_base_url() -> str:
    ensure_direct_embedding_route()
    base = embedding_base_url()
    if not base:
        raise RuntimeError(
            "OPENAI_EMBEDDING_BASE_URL or EMBEDDING_BINDING_HOST is required "
            "(BGE vLLM, typically http://127.0.0.1:26000/v1). "
            "Export it in train_grpo.sh / launch scripts."
        )
    return base.rstrip("/")


def http_health_url(service_url: str) -> str:
    """Derive ``GET /health`` from a retrieve / NER / OpenAI ``/v1`` base URL."""
    url = service_url.strip().rstrip("/")
    if url.endswith("/retrieve"):
        url = url[: -len("/retrieve")]
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    return url.rstrip("/") + "/health"


def ping_http_health(service_url: str, *, timeout: float = 10.0, label: str = "service") -> None:
    health = http_health_url(service_url)
    try:
        with direct_urlopen(health, timeout=timeout, method="GET") as resp:
            status = getattr(resp, "status", 200)
            if int(status) != 200:
                raise RuntimeError(f"{label} health {health} returned HTTP {status}")
    except Exception as exc:
        raise RuntimeError(f"{label} not reachable at {health}: {exc}") from exc

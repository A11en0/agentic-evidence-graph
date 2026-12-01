"""HTTP client for the shared NER service (``ner_http_server``).

Presents ``batch_ner`` / ``questions_ner`` like local ``SpacyNER``.
"""

from __future__ import annotations

import json
import logging
import urllib.error
from typing import Any

from src.common.env import direct_urlopen

logger = logging.getLogger(__name__)


class NerHttpClient:
    """HTTP NER client: ``POST /v1/ner`` and ``POST /v1/questions_ner``."""

    def __init__(self, base_url: str, *, timeout: float = 120.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._timing = {
            "batch_ner_calls": 0,
            "passages_total": 0,
            "passages_miss": 0,
            "ner_compute_total_s": 0.0,
        }
        self._last_server_timing: dict[str, int | float] = {}

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = self._base_url + path
        body = json.dumps(payload).encode("utf-8")
        try:
            with direct_urlopen(
                url,
                data=body,
                timeout=self._timeout,
                headers={"Content-Type": "application/json"},
                method="POST",
            ) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:800]
            except Exception:
                pass
            logger.error("NerHttpClient request failed url=%s err=%s body=%s", url, exc, detail)
            raise
        except Exception as exc:
            logger.error("NerHttpClient request failed url=%s err=%s", url, exc)
            raise

    def batch_ner(
        self,
        hash_id_to_passage: dict[str, str],
        pipe_batch_size: int = 32,
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        entities, sentences, _ = self.batch_ner_with_sentences(hash_id_to_passage, pipe_batch_size)
        return entities, sentences

    def batch_ner_with_sentences(
        self,
        hash_id_to_passage: dict[str, str],
        pipe_batch_size: int = 32,
    ) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, dict[str, list[str]]]]:
        body = self._post(
            "/v1/ner",
            {"passages": hash_id_to_passage, "pipe_batch_size": int(pipe_batch_size)},
        )
        if body.get("error"):
            raise RuntimeError(f"NER service error: {body['error']}")
        scoped = body.get("passage_sentence_to_entities")
        if not isinstance(scoped, dict) or any(not isinstance(scoped.get(h), dict) for h in hash_id_to_passage):
            raise RuntimeError("NER service lacks passage sentence ownership; update ner_http_server")
        entities = body.get("entities") or {}
        sentence_to_entities = body.get("sentence_to_entities") or {}
        timing = body.get("timing") or {}
        self._last_server_timing = dict(timing)
        self._timing["batch_ner_calls"] = int(self._timing["batch_ner_calls"]) + 1
        self._timing["passages_total"] = int(self._timing["passages_total"]) + int(
            timing.get("passages_total", len(hash_id_to_passage))
        )
        self._timing["passages_miss"] = int(self._timing["passages_miss"]) + int(
            timing.get("passages_miss", 0)
        )
        self._timing["ner_compute_total_s"] = float(self._timing["ner_compute_total_s"]) + float(
            timing.get("ner_compute_total_s", 0.0)
        )
        return entities, sentence_to_entities, scoped

    def questions_ner(self, questions: list[str], pipe_batch_size: int = 32) -> dict[str, set[str]]:
        body = self._post(
            "/v1/questions_ner",
            {"questions": list(questions), "pipe_batch_size": int(pipe_batch_size)},
        )
        if body.get("error"):
            raise RuntimeError(f"NER service error: {body['error']}")
        return {q: set(v) for q, v in (body.get("questions") or {}).items()}

    def get_timing_stats(self) -> dict[str, int | float]:
        merged = dict(self._last_server_timing or {})
        merged.update(self._timing)
        passages_total = int(merged.get("passages_total") or 0)
        merged["passages_miss_rate"] = (
            float(merged.get("passages_miss") or 0) / passages_total if passages_total else 0.0
        )
        return merged

    def reset_timing_stats(self) -> None:
        self._timing = {
            "batch_ner_calls": 0,
            "passages_total": 0,
            "passages_miss": 0,
            "ner_compute_total_s": 0.0,
        }
        self._last_server_timing = {}

#!/usr/bin/env python3
"""FastAPI NER service: one persistent spaCy model.

Endpoints:
  GET  /health
  POST /v1/ner              passages: {hash: text}
  POST /v1/questions_ner    questions: [str]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logger = logging.getLogger("ner_http_server")
logging.basicConfig(level=logging.INFO)


class NerRequest(BaseModel):
    passages: dict[str, str] = Field(default_factory=dict)
    pipe_batch_size: int = 32


class QuestionsNerRequest(BaseModel):
    questions: list[str] = Field(default_factory=list)
    pipe_batch_size: int = 32


def load_ner_model(*, model: str, use_gpu: bool, gpu_id: int) -> Any:
    from src.common.spacy_ner import SpacyNER

    ner = SpacyNER(
        model,
        passage_ner_cache_path=None,
        use_gpu=bool(use_gpu),
        gpu_id=gpu_id,
    )
    ner.batch_ner({"__warmup__": "Barack Obama was born in Hawaii."}, pipe_batch_size=1)
    logger.info("NER model ready: model=%s gpu=%s", model, use_gpu)
    return ner


def create_app(ner_model: Any) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ner")
    def ner(req: NerRequest) -> dict[str, Any]:
        try:
            entities, sentence_to_entities, passage_sentence_to_entities = ner_model.batch_ner_with_sentences(
                dict(req.passages),
                int(req.pipe_batch_size),
            )
            return {
                "entities": entities,
                "sentence_to_entities": dict(sentence_to_entities),
                "passage_sentence_to_entities": passage_sentence_to_entities,
                "timing": ner_model.get_timing_stats(),
            }
        except Exception as exc:
            logger.exception("POST /v1/ner failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v1/questions_ner")
    def questions_ner(req: QuestionsNerRequest) -> dict[str, Any]:
        try:
            result = ner_model.questions_ner(list(req.questions), int(req.pipe_batch_size))
            return {"questions": {k: sorted(v) for k, v in result.items()}}
        except Exception as exc:
            logger.exception("POST /v1/questions_ner failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="SandGraph shared NER HTTP service")
    parser.add_argument("--model", default=os.environ.get("SANDGRAPH_SPACY_MODEL", "en_core_web_trf"))
    parser.add_argument("--use-gpu", type=int, default=int(os.environ.get("SANDGRAPH_SPACY_USE_GPU", "1")))
    parser.add_argument("--gpu-id", type=int, default=int(os.environ.get("SANDGRAPH_SPACY_GPU_ID", "0")))
    parser.add_argument("--host", default=os.environ.get("SANDGRAPH_NER_HTTP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SANDGRAPH_NER_HTTP_PORT", "45001")))
    args = parser.parse_args()

    ner_model = load_ner_model(model=args.model, use_gpu=bool(args.use_gpu), gpu_id=args.gpu_id)
    app = create_app(ner_model)
    logger.info("NER HTTP server listening on %s:%s", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

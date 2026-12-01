from src.data.chunking import chunk_corpus
from src.common.embedding_client import OpenAIEmbeddingClient
from src.common.hash_utils import compute_mdhash_id
from src.common.env import (
    embedding_base_url,
    eval_llm_base_url,
    eval_llm_model_id,
    llm_base_url,
    llm_chat_extra_body,
    llm_enable_thinking_from_env,
    openai_api_key,
)
from src.common.llm import LLM_Model, OpenAILLMClient, strip_thinking_content

__all__ = [
    "chunk_corpus",
    "compute_mdhash_id",
    "OpenAIEmbeddingClient",
    "SpacyNER",
    "embedding_base_url",
    "eval_llm_base_url",
    "eval_llm_model_id",
    "llm_base_url",
    "llm_chat_extra_body",
    "llm_enable_thinking_from_env",
    "openai_api_key",
    "LLM_Model",
    "OpenAILLMClient",
    "strip_thinking_content",
]


def __getattr__(name: str):
    if name == "SpacyNER":
        from src.common.spacy_ner import SpacyNER

        return SpacyNER
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

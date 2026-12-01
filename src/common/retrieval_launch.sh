#!/usr/bin/env bash
# Launch the shared Search-R1 / SandGraph dense retrieval server (POST /retrieve).
# Query embeddings go to EMBEDDING_* / port 26000 — start BGE vLLM first.
#
# INDEX_PATH=datasets/graph_r1/hotpotqa_musique/passage_embedding.parquet PORT=8010 TOPK=5 setsid bash src/common/retrieval_launch.sh > src/verl/recipe/sandgraph/logs/retriever_hotpotqa_musique.log 2>&1 &
# INDEX_PATH=datasets/graph_r1/2wikimultihopqa/passage_embedding.parquet PORT=8011 TOPK=5 setsid bash src/common/retrieval_launch.sh > src/verl/recipe/sandgraph/logs/retriever_2wikimultihopqa.log 2>&1 &
# INDEX_PATH=datasets/graph_r1/hotpotqa/passage_embedding.parquet PORT=8012 TOPK=5 setsid bash src/common/retrieval_launch.sh > src/verl/recipe/sandgraph/logs/retriever_hotpotqa.log 2>&1 &
# INDEX_PATH=datasets/graph_r1/musique/passage_embedding.parquet PORT=8013 TOPK=5 setsid bash src/common/retrieval_launch.sh > src/verl/recipe/sandgraph/logs/retriever_musique.log 2>&1 &
# INDEX_PATH=datasets/graph_r1/nq/passage_embedding.parquet PORT=8014 TOPK=5 setsid bash src/common/retrieval_launch.sh > src/verl/recipe/sandgraph/logs/retriever_nq.log 2>&1 &
# INDEX_PATH=datasets/graph_r1/popqa/passage_embedding.parquet PORT=8015 TOPK=5 setsid bash src/common/retrieval_launch.sh > src/verl/recipe/sandgraph/logs/retriever_popqa.log 2>&1 &
# INDEX_PATH=datasets/graph_r1/triviaqa/passage_embedding.parquet PORT=8016 TOPK=5 setsid bash src/common/retrieval_launch.sh > src/verl/recipe/sandgraph/logs/retriever_triviaqa.log 2>&1 &
# INDEX_PATH=datasets/graph_r1/bamboogle/passage_embedding.parquet PORT=8017 TOPK=5 setsid bash src/common/retrieval_launch.sh > src/verl/recipe/sandgraph/logs/retriever_bamboogle.log 2>&1 &

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

INDEX_PATH="${INDEX_PATH:?Set INDEX_PATH to a passage_embedding.parquet}"
PORT="${PORT:-8000}"
TOPK="${TOPK:-3}"

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
# Persist cl100k_base across reboots (tiktoken defaults to /tmp).
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$HOME/.cache/tiktoken}"
HOST="${SANDGRAPH_RETRIEVE_HTTP_HOST:-127.0.0.1}"
# Prefer conda `python` over system `python3` (Rocky 8 = 3.6).
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi
"${PYTHON_BIN}" -m src.common.retrieval_http_server \
  --index_path "$INDEX_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --topk "$TOPK"

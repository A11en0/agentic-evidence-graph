#!/usr/bin/env bash
# Launch the shared SandGraph NER HTTP service.
# Put spaCy-trf on the GPU you want (may share the BGE card).
#
# CUDA_VISIBLE_DEVICES=7 PORT=45001 setsid bash src/common/ner_launch.sh > src/verl/recipe/sandgraph/logs/ner_service.log 2>&1 &

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PORT="${PORT:-45001}"
# Do not use $HOST — it is often the machine hostname and fails DNS bind.
BIND_HOST="${SANDGRAPH_NER_HTTP_HOST:-0.0.0.0}"
USE_GPU="${SANDGRAPH_SPACY_USE_GPU:-1}"

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
python3 -m src.common.ner_http_server \
  --host "$BIND_HOST" \
  --port "$PORT" \
  --use-gpu "$USE_GPU"

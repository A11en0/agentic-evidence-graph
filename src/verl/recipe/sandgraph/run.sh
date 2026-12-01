#!/usr/bin/env bash
# SandGraph: train → merge LoRA → eval on the same GPUs.
#
#   cd src/verl
#   RUN_TAG=r325 CUDA_VISIBLE_DEVICES=0,1 NGPUS=2 \
#     setsid bash recipe/sandgraph/run.sh > recipe/sandgraph/logs/train_eval_r325.log 2>&1 &
#
# Optional override: MODEL_EXPORT_ROOT=/path/to/models/sandgraph-grpo

set -euo pipefail
_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RECIPE=sandgraph
export TRAIN_SCRIPT=recipe/sandgraph/train_grpo.sh
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-sandgraph-grpo-mixture-qwen3-4b-lora32}"
export MODEL_EXPORT_ROOT="${MODEL_EXPORT_ROOT:-${SANDGRAPH_RUNTIME_ROOT:-$PWD/sandgraph-runtime}/models/sandgraph-grpo}"
exec bash "$_DIR/../common/run_train_eval.sh"

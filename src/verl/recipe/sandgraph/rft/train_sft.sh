#!/usr/bin/env bash
# SandGraph RFT SFT: LoRA CE on filtered SIO step pairs, 1 epoch.
#
#   cd src/verl
#   TRAIN_FILE=$SANDGRAPH_REPO_ROOT/datasets/rft/rft_sft.parquet \
#   BASE_MODEL=$HOME/models/Qwen/Qwen3-1.7B \
#   EXPERIMENT_NAME=sandgraph-rft-sft-qwen3-1.7b-lora32 RUN_TAG=sft1 \
#     bash recipe/sandgraph/rft/train_sft.sh

set -euo pipefail

export LIBRARY_PATH="/usr/local/cuda/lib64/stubs:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64/stubs:${LD_LIBRARY_PATH:-}"

_sandgraph_cublas_dir() {
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    for _py in python3.10 python3.11; do
      _d="${CONDA_PREFIX}/lib/${_py}/site-packages/nvidia/cublas/lib"
      if [[ -d "$_d" ]]; then
        echo "$_d"
        return 0
      fi
    done
  fi
  return 1
}
if _cublas="$(_sandgraph_cublas_dir)"; then
  export LD_LIBRARY_PATH="${_cublas}:${LD_LIBRARY_PATH:-}"
fi

SANDGRAPH_RUNTIME_ROOT="${SANDGRAPH_RUNTIME_ROOT:-$HOME/sandgraph-runtime}"
export TMPDIR="${TMPDIR:-$SANDGRAPH_RUNTIME_ROOT/tmp}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$SANDGRAPH_RUNTIME_ROOT/torchinductor}"
export WANDB_DIR="${WANDB_DIR:-$SANDGRAPH_RUNTIME_ROOT/wandb}"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$WANDB_DIR" "$SANDGRAPH_RUNTIME_ROOT/hydra" 2>/dev/null || true

cd "$(dirname "$0")/../../.."
export SANDGRAPH_REPO_ROOT="$(cd ../.. && pwd)"
export PYTHONPATH="$PWD:$SANDGRAPH_REPO_ROOT"
CONFIG_DIR="$PWD/recipe/sandgraph/rft/config"

export VERL_LOGGING_LEVEL="INFO"
export VERL_SFT_LOGGING_LEVEL="INFO"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-sandgraph-grpo}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-sandgraph-rft-sft-qwen3-1.7b-lora32}"
export RECIPE="${RECIPE:-sandgraph}"
# shellcheck source=../../common/run_dirs.sh
source "$PWD/recipe/common/run_dirs.sh"

if [[ -n "${WANDB_RUN_ID:-}" ]]; then
  export WANDB_RUN_ID
  export WANDB_RESUME="${WANDB_RESUME:-must}"
  echo "[train_sft] wandb resume id=$WANDB_RUN_ID resume=$WANDB_RESUME"
fi

HYDRA_RUN_TAG="${HYDRA_RUN_TAG:-$(date +%Y-%m-%d_%H-%M-%S)}"
HYDRA_RUN_DIR="${HYDRA_RUN_DIR:-$SANDGRAPH_RUNTIME_ROOT/hydra/sandgraph_rft_sft/$EXPERIMENT_NAME/$HYDRA_RUN_TAG}"
mkdir -p "$HYDRA_RUN_DIR" recipe/sandgraph/rft/logs

export BASE_MODEL="${BASE_MODEL:-$HOME/models/Qwen/Qwen3-1.7B}"
export TRAIN_FILE="${TRAIN_FILE:-$SANDGRAPH_REPO_ROOT/datasets/rft/rft_sft.parquet}"
if [[ ! -f "$TRAIN_FILE" ]]; then
  echo "ERROR: TRAIN_FILE not found: $TRAIN_FILE" >&2
  echo "Run export_rft_parquet.py first." >&2
  exit 1
fi

NNODES="${NNODES:-1}"
NGPUS_PER_NODE="${NGPUS_PER_NODE:-${NGPUS:-2}}"
NGPUS="$NGPUS_PER_NODE"
export NNODES NGPUS_PER_NODE NGPUS
if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then
  if [[ "$NGPUS_PER_NODE" -eq 1 ]]; then
    export CUDA_VISIBLE_DEVICES=0
  else
    export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NGPUS_PER_NODE - 1)))"
  fi
fi
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29611}"

_torchrun_args=(--nnodes="$NNODES" --nproc_per_node="$NGPUS_PER_NODE")
if [[ "$NNODES" -gt 1 ]]; then
  NODE_RANK="${NODE_RANK:-${SLURM_PROCID:-0}}"
  _torchrun_args+=(
    --rdzv_backend=c10d
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}"
    --node_rank="$NODE_RANK"
  )
else
  _torchrun_args+=(--standalone)
fi

echo "topology NNODES=${NNODES} NGPUS_PER_NODE=${NGPUS_PER_NODE} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "model BASE_MODEL=${BASE_MODEL} EXPERIMENT_NAME=${EXPERIMENT_NAME} CKPT_DIR=${CKPT_DIR}"
echo "data TRAIN_FILE=${TRAIN_FILE}"

# shellcheck disable=SC2206
_extra_hydra=( ${TRAIN_HYDRA_OVERRIDES:-} )

PYTHONUNBUFFERED=1 torchrun "${_torchrun_args[@]}" \
    -m verl.trainer.sft_trainer \
    --config-path="$CONFIG_DIR" \
    --config-name=sandgraph_sft \
    hydra.run.dir="$HYDRA_RUN_DIR" \
    hydra.job.chdir=false \
    data.train_files="$TRAIN_FILE" \
    data.train_batch_size=64 \
    data.max_length=8192 \
    data.apply_chat_template_kwargs.enable_thinking=false \
    model.path="$BASE_MODEL" \
    model.lora_rank=32 \
    model.lora_alpha=64 \
    model.target_modules=all-linear \
    optim.lr=1.0e-4 \
    trainer.project_name="$WANDB_PROJECT" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node="$NGPUS_PER_NODE" \
    trainer.nnodes="$NNODES" \
    trainer.total_epochs=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.max_ckpt_to_keep=1 \
    trainer.default_local_dir="$CKPT_DIR" \
    "trainer.logger=['console','wandb']" \
    "${RESUME_HYDRA_ARGS[@]}" \
    "${_extra_hydra[@]}"

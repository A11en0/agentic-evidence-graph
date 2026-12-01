#!/usr/bin/env bash
# SandGraph RFT sampling: val_only over train parquet, n>1, do_sample.
# val_batch_size must stay ~train_batch_size (default 64). Leaving it unset
# sends the whole 5120-prompt train set as one val batch and retrieve times out.
#
#   cd src/verl
#   BASE_MODEL=$HOME/models/Qwen/Qwen3-1.7B NGPUS=2 CUDA_VISIBLE_DEVICES=0,1 \
#     bash recipe/sandgraph/rft/sample_rft.sh
#
# Optional LoRA sampler:
#   LORA_ADAPTER=.../lora_adapter bash recipe/sandgraph/rft/sample_rft.sh
#
# Pass B (failed subset):
#   VAL_FILE=datasets/rft/train_failed.parquet RFT_N=8 \
#     OUTPUT_DIR=results/rft/.../n8 bash recipe/sandgraph/rft/sample_rft.sh
#
# Needs retrieve / NER / embed HTTP (same as GRPO). Dump: $OUTPUT_DIR/raw/*.jsonl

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
export RAY_TMPDIR="${RAY_TMPDIR:-$SANDGRAPH_RUNTIME_ROOT/ray}"
export TMPDIR="${TMPDIR:-$SANDGRAPH_RUNTIME_ROOT/tmp}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$SANDGRAPH_RUNTIME_ROOT/torchinductor}"
mkdir -p "$RAY_TMPDIR" "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$SANDGRAPH_RUNTIME_ROOT/hydra" 2>/dev/null || true
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export RAY_memory_usage_threshold=0.99
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export SANDGRAPH_REPO_ROOT="${SANDGRAPH_REPO_ROOT:-$(cd ../.. && pwd)}"
export PYTHONPATH="$PWD:$SANDGRAPH_REPO_ROOT"
CONFIG_DIR="$PWD/recipe/sandgraph/conf"

export VERL_LOGGING_LEVEL="${VERL_LOGGING_LEVEL:-INFO}"
export WANDB_DIR="${WANDB_DIR:-$SANDGRAPH_RUNTIME_ROOT/wandb}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_PROJECT="${WANDB_PROJECT:-sandgraph-grpo}"

export BASE_MODEL="${BASE_MODEL:-$HOME/models/Qwen/Qwen3-1.7B}"
export VAL_FILE="${VAL_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/hotpotqa_musique/train.parquet}"
export TRAIN_FILE="${TRAIN_FILE:-$VAL_FILE}"
export INDEX_PATH="${INDEX_PATH:-$(dirname "$VAL_FILE")/passage_embedding.parquet}"
export SANDGRAPH_NER_HTTP_URL="${SANDGRAPH_NER_HTTP_URL:-http://127.0.0.1:45001}"
export EMBEDDING_MODEL="${EMBEDDING_MODEL:-$HOME/models/BAAI/bge-large-en-v1.5}"
export APPLY_CHAT_TEMPLATE_ENABLE_THINKING="${APPLY_CHAT_TEMPLATE_ENABLE_THINKING:-false}"

NNODES="${NNODES:-1}"
NGPUS_PER_NODE="${NGPUS_PER_NODE:-${NGPUS:-2}}"
NGPUS_TOTAL=$((NNODES * NGPUS_PER_NODE))
export NNODES NGPUS_PER_NODE NGPUS_TOTAL
export NGPUS="$NGPUS_PER_NODE"
if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then
  if [[ "$NGPUS_PER_NODE" -eq 1 ]]; then
    export CUDA_VISIBLE_DEVICES=0
  else
    export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NGPUS_PER_NODE - 1)))"
  fi
fi

# Sourced by the Slurm rank script *before* `ray start` so raylets inherit PYTHONPATH.
if [[ "${SANDGRAPH_EXPORT_ONLY:-0}" == 1 ]]; then
  return 0 2>/dev/null || exit 0
fi

RFT_N="${RFT_N:-4}"
RFT_TAG="${RFT_TAG:-n${RFT_N}}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-sandgraph-rft-qwen3-1.7b}"
DATASET_NAME="$(basename "$(dirname "$VAL_FILE")")"
OUTPUT_DIR="${OUTPUT_DIR:-$SANDGRAPH_REPO_ROOT/results/rft/${EXPERIMENT_NAME}/${DATASET_NAME}/${RFT_TAG}}"
RAW_DIR="${OUTPUT_DIR}/raw"
HYDRA_RUN_TAG="${HYDRA_RUN_TAG:-$(date +%Y-%m-%d_%H-%M-%S)}"
HYDRA_RUN_DIR="${HYDRA_RUN_DIR:-$SANDGRAPH_RUNTIME_ROOT/hydra/sandgraph_rft/$EXPERIMENT_NAME/$HYDRA_RUN_TAG}"
mkdir -p "$HYDRA_RUN_DIR" "$RAW_DIR"

_lora_args=()
if [[ -n "${LORA_ADAPTER:-}" ]]; then
  if [[ ! -f "$LORA_ADAPTER/adapter_config.json" ]]; then
    echo "ERROR: LORA_ADAPTER missing adapter_config.json: $LORA_ADAPTER" >&2
    exit 1
  fi
  _lora_args+=(
    actor_rollout_ref.model.lora_adapter_path="$LORA_ADAPTER"
    actor_rollout_ref.model.lora_rank=32
    actor_rollout_ref.model.lora_alpha=64
    actor_rollout_ref.model.target_modules=all-linear
  )
else
  _lora_args+=(actor_rollout_ref.model.lora_rank=0)
fi

if [[ ! -f "$VAL_FILE" ]]; then
  echo "ERROR: VAL_FILE not found: $VAL_FILE" >&2
  exit 1
fi
if [[ ! -f "$INDEX_PATH" ]]; then
  echo "ERROR: INDEX_PATH not found: $INDEX_PATH" >&2
  exit 1
fi

echo "============================================"
echo "SandGraph RFT sample (val_only)"
echo "  BASE_MODEL=$BASE_MODEL"
echo "  LORA_ADAPTER=${LORA_ADAPTER:-<base>}"
echo "  VAL_FILE=$VAL_FILE"
echo "  RFT_N=$RFT_N val_batch_size=${VAL_BATCH_SIZE:-64} do_sample=true temperature=1.0"
echo "  OUTPUT_DIR=$OUTPUT_DIR"
echo "  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES NNODES=$NNODES NGPUS_PER_NODE=$NGPUS_PER_NODE NGPUS_TOTAL=$NGPUS_TOTAL"
echo "  gpu_memory_utilization=${EVAL_GPU_MEMORY_UTILIZATION:-0.6} max_model_len=${MAX_MODEL_LEN:-8192}"
echo "============================================"

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo_sync \
    --config-path="$CONFIG_DIR" \
    --config-name=sandgraph_grpo \
    hydra.run.dir="$HYDRA_RUN_DIR" \
    hydra.job.chdir=false \
    algorithm.adv_estimator=gpgpo \
    algorithm.use_kl_in_reward=false \
    reward.custom_reward_function.path=pkg://recipe.sandgraph.rft.reward \
    reward.custom_reward_function.name=compute_score \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.val_max_samples=-1 \
    data.train_batch_size=64 \
    data.val_batch_size="${VAL_BATCH_SIZE:-64}" \
    data.max_prompt_length=4096 \
    data.max_response_length=500 \
    data.apply_chat_template_kwargs.enable_thinking="$APPLY_CHAT_TEMPLATE_ENABLE_THINKING" \
    actor_rollout_ref.model.path="$BASE_MODEL" \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    "${_lora_args[@]}" \
    actor_rollout_ref.rollout.n="$RFT_N" \
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN:-8192}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${EVAL_GPU_MEMORY_UTILIZATION:-0.6}" \
    actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.do_sample=true \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=true \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.n="$RFT_N" \
    actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    actor_rollout_ref.rollout.multi_turn.max_turns=10 \
    recipe.sandgraph.retrieve_topk=5 \
    recipe.sandgraph.outcome_reward=em \
    recipe.sandgraph.answer_reward_coef=1.0 \
    recipe.sandgraph.format_reward_coef=0.1 \
    recipe.sandgraph.prune_tool_bonus=0.1 \
    recipe.sandgraph.verify_tool_bonus=0.0 \
    recipe.sandgraph.invalid_action_penalty_coef=1.0 \
    recipe.sandgraph.gigpo_gamma=0.95 \
    recipe.sandgraph.phi_alpha=1.0 \
    recipe.sandgraph.phi_sim=embed \
    recipe.sandgraph.phi_tau=0.4 \
    recipe.sandgraph.phi_hinge=true \
    recipe.sandgraph.ppr_k=3 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.optim.lr=5e-6 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=7000 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=42500 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=42500 \
    trainer.project_name="${WANDB_PROJECT}" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node="$NGPUS_PER_NODE" \
    trainer.nnodes="$NNODES" \
    trainer.total_epochs=1 \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.val_before_train=true \
    trainer.val_only=true \
    trainer.best_ckpt.enabled=false \
    trainer.resume_mode=disable \
    "trainer.logger=['console']" \
    trainer.validation_data_dir="$RAW_DIR" \
    trainer.default_local_dir="checkpoints/$EXPERIMENT_NAME" \
    trainer.rollout_data_dir=null

echo "[sample_rft] raw dump → $RAW_DIR"
python3 -m src.eval.normalize_val_dump \
    --raw-dir "$RAW_DIR" \
    --val-parquet "$VAL_FILE" \
    --output-dir "$OUTPUT_DIR" || true

python3 - <<PY
import json
from pathlib import Path
p = Path(r"""$OUTPUT_DIR""") / "run_manifest.json"
meta = json.loads(p.read_text()) if p.is_file() else {}
meta.update({
    "baseline": "sandgraph_rft_sample",
    "rft_n": int("""$RFT_N"""),
    "val_file": r"""$VAL_FILE""",
    "index_path": r"""$INDEX_PATH""",
    "lora_adapter": r"""${LORA_ADAPTER:-}""",
    "base_model": r"""$BASE_MODEL""",
    "output_dir": r"""$OUTPUT_DIR""",
})
p.write_text(json.dumps(meta, indent=2) + "\n")
PY

echo "Done. OUTPUT_DIR=$OUTPUT_DIR"
echo "Export: python -m recipe.sandgraph.rft.export_rft_parquet --dumps $OUTPUT_DIR --out datasets/rft/rft_sft.parquet"

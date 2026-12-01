#!/usr/bin/env bash
# SandGraph val_only evaluation (same GenerationManager as training).
#
# Loads base HF weights + exported PEFT adapter via
#   actor_rollout_ref.model.lora_adapter_path
# Does NOT use trainer.resume_from_path (full actor / FSDP ckpt).
#
# Prerequisites:
#   0. conda activate sandgraph
#   1. INDEX_PATH = passage_embedding.parquet (same corpus as VAL_FILE)
#   2. VAL_FILE = training-schema parquet (datasets/graph_r1/<name>/{val,test}.parquet)
#   3. OUTPUT_DIR = run directory (run output dir)
#
# Examples:
#   cd src/verl
#   OUTPUT_DIR=$SANDGRAPH_REPO_ROOT/results/results-qwen3-4b/musique/sandgraph/r319_global_step_160 \
#     VAL_FILE=$SANDGRAPH_REPO_ROOT/datasets/graph_r1/musique/test.parquet \
#     INDEX_PATH=$SANDGRAPH_REPO_ROOT/datasets/graph_r1/musique/passage_embedding.parquet \
#     bash recipe/sandgraph/evaluate.sh
#
# Outputs under OUTPUT_DIR:
#   raw/*.jsonl          verl trainer dump
#   predictions.json     unified schema (for offline metrics)
#   run_manifest.json
#   metrics.json         EM/F1 + retrieval_* when retrieved_passages is present
#   metrics_sandgraph_extra.json  optional (needs trajectory; skip if val dump has none)

set -euo pipefail
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES RAY_ADDRESS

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

cd "$(dirname "$0")/../.."
export SANDGRAPH_REPO_ROOT="$(cd ../.. && pwd)"
export PYTHONPATH="$PWD:$SANDGRAPH_REPO_ROOT"
CONFIG_DIR="$PWD/recipe/sandgraph/conf"

export VERL_LOGGING_LEVEL="${VERL_LOGGING_LEVEL:-INFO}"
export WANDB_DIR="${WANDB_DIR:-$SANDGRAPH_RUNTIME_ROOT/wandb}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_PROJECT="${WANDB_PROJECT:-sandgraph-grpo}"

# --- user overrides ---
export BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
# export LORA_ADAPTER="${LORA_ADAPTER:-/path/to/lora_adapter}"
export LORA_ADAPTER="${LORA_ADAPTER:-}"

# export TRAIN_FILE="${TRAIN_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/2wikimultihopqa/train.parquet}"
# export VAL_FILE="${VAL_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/2wikimultihopqa/test.parquet}"
# export SEARCH_R1_RETRIEVER_URL="${SEARCH_R1_RETRIEVER_URL:-http://127.0.0.1:8011/retrieve}"
# NGPUS=2
# export CUDA_VISIBLE_DEVICES=0,1

# export TRAIN_FILE="${TRAIN_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/hotpotqa/train.parquet}"
# export VAL_FILE="${VAL_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/hotpotqa/test.parquet}"
# export SEARCH_R1_RETRIEVER_URL="${SEARCH_R1_RETRIEVER_URL:-http://127.0.0.1:8012/retrieve}"
# NGPUS=2
# export CUDA_VISIBLE_DEVICES=2,3

# export TRAIN_FILE="${TRAIN_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/musique/train.parquet}"
# export VAL_FILE="${VAL_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/musique/test.parquet}"
# export SEARCH_R1_RETRIEVER_URL="${SEARCH_R1_RETRIEVER_URL:-http://127.0.0.1:8013/retrieve}"
# NGPUS=2
# export CUDA_VISIBLE_DEVICES=4,5

# export TRAIN_FILE="${TRAIN_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/nq/train.parquet}"
# export VAL_FILE="${VAL_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/nq/test.parquet}"
# export SEARCH_R1_RETRIEVER_URL="${SEARCH_R1_RETRIEVER_URL:-http://127.0.0.1:8014/retrieve}"
# NGPUS=2
# export CUDA_VISIBLE_DEVICES=0,1

# export TRAIN_FILE="${TRAIN_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/popqa/train.parquet}"
# export VAL_FILE="${VAL_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/popqa/test.parquet}"
# export SEARCH_R1_RETRIEVER_URL="${SEARCH_R1_RETRIEVER_URL:-http://127.0.0.1:8015/retrieve}"
# NGPUS=2
# export CUDA_VISIBLE_DEVICES=2,3

# export VAL_FILE="${VAL_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/triviaqa/test.parquet}"
# export TRAIN_FILE="${TRAIN_FILE:-$VAL_FILE}"
# export SEARCH_R1_RETRIEVER_URL="${SEARCH_R1_RETRIEVER_URL:-http://127.0.0.1:8016/retrieve}"
# NGPUS="${NGPUS:-2}"
# export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5}"

export INDEX_PATH="${INDEX_PATH:-$(dirname "$VAL_FILE")/passage_embedding.parquet}"
export SANDGRAPH_NER_HTTP_URL="${SANDGRAPH_NER_HTTP_URL:-http://127.0.0.1:45001}"

export EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-large-en-v1.5}"
export APPLY_CHAT_TEMPLATE_ENABLE_THINKING="${APPLY_CHAT_TEMPLATE_ENABLE_THINKING:-false}"
if [[ -n "${EVAL_RESULT_TAG:-}" ]]; then
  TAG="${EVAL_RESULT_TAG}"
elif [[ -z "${LORA_ADAPTER:-}" ]]; then
  echo "ERROR: need LORA_ADAPTER or EVAL_RESULT_TAG for results/ tag" >&2
  exit 1
else
  TAG="$(basename "$(dirname "$(dirname "$LORA_ADAPTER")")")_$(basename "$(dirname "$LORA_ADAPTER")")"
  _suffix="${TAG_SUFFIX:-}"
  if [[ -n "${_suffix}" && "${_suffix:0:1}" != "_" && "${_suffix:0:1}" != "-" ]]; then
    _suffix="_${_suffix}"
  fi
  TAG="${TAG}${_suffix}"
fi
unset _suffix
export EXPERIMENT_NAME="${EVAL_EXPERIMENT_NAME:-sandgraph-val_only-${TAG}}"
HYDRA_RUN_TAG="${HYDRA_RUN_TAG:-$(date +%Y-%m-%d_%H-%M-%S)}"
HYDRA_RUN_DIR="${HYDRA_RUN_DIR:-$SANDGRAPH_RUNTIME_ROOT/hydra/sandgraph/$EXPERIMENT_NAME/$HYDRA_RUN_TAG}"

DATASET_NAME="$(basename "$(dirname "$VAL_FILE")")"
OUTPUT_DIR="${OUTPUT_DIR:-$SANDGRAPH_REPO_ROOT/results/results-qwen3-4b/${DATASET_NAME}/sandgraph/${TAG}}"
RAW_DIR="${OUTPUT_DIR}/raw"
mkdir -p "$HYDRA_RUN_DIR" "$RAW_DIR"

_lora_args=()
if [[ -n "${LORA_ADAPTER:-}" && "$LORA_ADAPTER" != "none" ]]; then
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
if [[ ! -d "$BASE_MODEL" ]]; then
  echo "ERROR: BASE_MODEL not found: $BASE_MODEL" >&2
  exit 1
fi
if [[ ! -f "$INDEX_PATH" ]]; then
  echo "ERROR: INDEX_PATH not found: $INDEX_PATH" >&2
  exit 1
fi

echo "============================================"
echo "SandGraph val_only"
echo "  BASE_MODEL=$BASE_MODEL"
echo "  LORA_ADAPTER=${LORA_ADAPTER:-<none full-FT>}"
echo "  VAL_FILE=$VAL_FILE"
echo "  INDEX_PATH=$INDEX_PATH"
echo "  OUTPUT_DIR=$OUTPUT_DIR"
echo "  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES NGPUS=$NGPUS"
echo "  hydra.run.dir=$HYDRA_RUN_DIR"
echo "============================================"


PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo_sync \
    --config-path="$CONFIG_DIR" \
    --config-name=sandgraph_grpo \
    hydra.run.dir="$HYDRA_RUN_DIR" \
    hydra.job.chdir=false \
    algorithm.adv_estimator=gpgpo \
    algorithm.use_kl_in_reward=false \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=500 \
    data.apply_chat_template_kwargs.enable_thinking="$APPLY_CHAT_TEMPLATE_ENABLE_THINKING" \
    actor_rollout_ref.model.path="$BASE_MODEL" \
    "${_lora_args[@]}" \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.max_model_len=8192 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=true \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=false \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    actor_rollout_ref.rollout.multi_turn.max_turns=10 \
    recipe.sandgraph.retrieve_topk=5 \
    recipe.sandgraph.outcome_reward=em \
    recipe.sandgraph.answer_reward_coef=1.0 \
    recipe.sandgraph.format_reward_coef=0.1 \
    recipe.sandgraph.refine_reward_coef=0.1 \
    recipe.sandgraph.prune_tool_bonus=0.1 \
    recipe.sandgraph.verify_tool_bonus=0.0 \
    recipe.sandgraph.invalid_action_penalty_coef=0.01 \
    recipe.sandgraph.gigpo_gamma=0.95 \
    recipe.sandgraph.phi_alpha=1.0 \
    recipe.sandgraph.phi_sim=embed \
    recipe.sandgraph.phi_tau=0.4 \
    recipe.sandgraph.phi_hinge=true \
    recipe.sandgraph.ppr_k=3 \
    +recipe.sandgraph.enable_retrieve_exclude_hashes=true \
    +recipe.sandgraph.ppr_question_seed_alpha=0.6 \
    +recipe.sandgraph.prioritize_frontier_anchors=true \
    +recipe.sandgraph.include_reasoning_note_in_history=true \
    +recipe.sandgraph.enable_combined_prune_expand=true \
    +recipe.sandgraph.retrieve_anchor_boost=0.0 \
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
    trainer.n_gpus_per_node="$NGPUS" \
    trainer.nnodes=1 \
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
    trainer.rollout_data_dir=null \
    "$@"

echo "[evaluate] normalizing raw dump → predictions.json"
python3 -m src.eval.normalize_val_dump \
    --raw-dir "$RAW_DIR" \
    --val-parquet "$VAL_FILE" \
    --output-dir "$OUTPUT_DIR"

python3 - <<PY
import json
from pathlib import Path
p = Path(r"""$OUTPUT_DIR""") / "run_manifest.json"
meta = json.loads(p.read_text()) if p.is_file() else {}
meta.update({
    "baseline": "sandgraph",
    "dataset": r"""$DATASET_NAME""",
    "val_file": r"""$VAL_FILE""",
    "index_path": r"""$INDEX_PATH""",
    "lora_adapter": r"""$LORA_ADAPTER""",
    "base_model": r"""$BASE_MODEL""",
    "output_dir": r"""$OUTPUT_DIR""",
})
p.write_text(json.dumps(meta, indent=2) + "\n")
PY

echo "[evaluate] computing offline metrics"
python3 -m src.eval.compute_metrics --run-dir "$OUTPUT_DIR"

echo "Done. OUTPUT_DIR=$OUTPUT_DIR"

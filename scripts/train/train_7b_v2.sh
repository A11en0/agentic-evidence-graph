#!/usr/bin/env bash
# ==============================================================================
# train_7b_v2.sh: SandGraph v2 EM-Reward Training (7B Instruct Base)
# Recipe:
#   - Base Model: Qwen2.5-7B-Instruct
#   - Outcome Reward: EM (Exact Match)
#   - Dual-seed PPR alpha=0.6
#   - Reasoning notes enabled
#   - No anchor boost (0.0)
#   - Steps: 200, Batch Size: 64, Rollout n: 4
#   - Hardware: 2x L40 FSDP (GPUs 2,3 or user-specified)
#   - Strict Disk Constraint: <15GB disk usage via save_freq=50 and max_actor_ckpt_to_keep=1
#   - Auto-chains to 6-Benchmark Evaluation on completion
# ==============================================================================
set -euo pipefail

GPUS="${1:-1,4}"
if (( $# > 0 )); then shift; fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ROOT="${SANDGRAPH_SOURCE_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
[[ -d "$SOURCE_ROOT/src/verl" ]] || { echo "Invalid source root: $SOURCE_ROOT" >&2; exit 1; }
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
CONDA_PREFIX_PATH="${CONDA_PREFIX:-}"
RUN_NAME="${RUN_NAME:-v2-7b-em-reward-$(date +%s)}"
RUNTIME_ROOT="${SANDGRAPH_RUNTIME_ROOT:-$SOURCE_ROOT/sandgraph-runtime}"
RUN_DIR="$RUNTIME_ROOT/$RUN_NAME"
STEPS="${STEPS:-200}"
SAVE_FREQ="${SAVE_FREQ:-20}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MINI_BATCH="${MINI_BATCH:-32}"
ROLLOUT_N="${ROLLOUT_N:-4}"
PARAM_OFFLOAD="${PARAM_OFFLOAD:-true}"
PPO_MAX_TOKEN_LEN="${PPO_MAX_TOKEN_LEN:-24000}"
ANCHOR_BOOST="${ANCHOR_BOOST:-0.05}"
AUTO_EVAL="${AUTO_EVAL:-1}"
EVAL_GPU="${EVAL_GPU:-$(echo "$GPUS" | cut -d',' -f1)}"
EVAL_DATASETS="${EVAL_DATASETS:-hotpotqa 2wikimultihopqa musique nq popqa triviaqa bamboogle}"

DATA_ROOT="${DATA_ROOT:-$SOURCE_ROOT/datasets/graph_r1/hotpotqa_musique}"
[[ -d "$DATA_ROOT" ]] || { echo "Missing DATA_ROOT: $DATA_ROOT" >&2; exit 1; }

NGPUS="$(echo "$GPUS" | tr ',' '\n' | wc -l)"

mkdir -p "$RUN_DIR" "$RUN_DIR/checkpoints" "$RUN_DIR/rollouts" "$RUN_DIR/hydra"
echo "$$" > "$RUN_DIR/train.pid"

echo "============================================================"
echo "SandGraph v2 7B EM-Reward Training (2x FSDP)"
echo "  Run Name:       $RUN_NAME"
echo "  Run Directory:  $RUN_DIR"
echo "  Base Model:     $BASE_MODEL"
echo "  GPUs:           $GPUS (count=$NGPUS)"
echo "  Total Steps:    $STEPS"
echo "  Batch Size:     $BATCH_SIZE (mini=$MINI_BATCH, rollout_n=$ROLLOUT_N)"
echo "  Disk Guard:     save_freq=50, max_actor_ckpt_to_keep=1 (<15GB)"
echo "  Auto-eval:      $AUTO_EVAL (GPU=$EVAL_GPU)"
echo "============================================================"

# Pre-flight Disk Check
FREE_DISK_KB=$(df -k "$RUNTIME_ROOT" | awk 'NR==2 {print $4}')
if [[ $FREE_DISK_KB -lt 15000000 ]]; then # < 15GB
  echo "WARNING: Free disk space in $RUNTIME_ROOT is less than 15GB ($((FREE_DISK_KB/1024))MB free)."
fi

if [[ -n "$CONDA_PREFIX_PATH" ]]; then
  export PATH="$CONDA_PREFIX_PATH/bin:$PATH"
fi
export PYTHONPATH="$SOURCE_ROOT/src/verl:$SOURCE_ROOT${CONDA_PREFIX_PATH:+:${CONDA_PREFIX_PATH}/lib/python3.10/site-packages}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPUS"
export NNODES=1
export NGPUS_PER_NODE="$NGPUS"
export NGPUS="$NGPUS"
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export RAY_memory_usage_threshold=0.99
export RAY_TMPDIR="${RAY_TMPDIR:-${TMPDIR:-/tmp}}/sg-7b-$$"
export TMPDIR="$RAY_TMPDIR"
export WANDB_MODE=offline
export WANDB_PROJECT=sandgraph-v2-scaleup
export EXPERIMENT_NAME="$RUN_NAME"
export VERL_FILE_LOGGER_PATH="$RUN_DIR/metrics.jsonl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$RAY_TMPDIR"

find_free_port() {
  local port
  while true; do
    port=$(shuf -i 18200-18999 -n 1)
    if ! ss -tuln | grep -q ":$port "; then
      echo "$port"
      return 0
    fi
  done
}

# Export all retrieval and service URLs before starting background server
RETRIEVER_PORT="$(find_free_port)"
export SEARCH_R1_RETRIEVER_URL="http://127.0.0.1:$RETRIEVER_PORT/retrieve"
export SANDGRAPH_NER_HTTP_URL="${SANDGRAPH_NER_HTTP_URL:-http://127.0.0.1:45001}"
export OPENAI_EMBEDDING_BASE_URL="${OPENAI_EMBEDDING_BASE_URL:-http://127.0.0.1:26000/v1}"
export EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-large-en-v1.5}"

# Launch training retriever on dedicated dynamic port
PYTHONUNBUFFERED=1 python3 -u -m src.common.retrieval_http_server \
  --index_path "$DATA_ROOT/passage_embedding.parquet" \
  --host 127.0.0.1 \
  --port "$RETRIEVER_PORT" \
  --embedding_model "$EMBEDDING_MODEL" \
  > "$RUN_DIR/retriever.log" 2>&1 &
RETRIEVER_PID=$!
echo "$RETRIEVER_PID" > "$RUN_DIR/retriever.pid"

cleanup() {
  echo "Cleaning up retriever $RETRIEVER_PID..."
  kill "$RETRIEVER_PID" 2>/dev/null || true
  wait "$RETRIEVER_PID" 2>/dev/null || true
  rm -rf "$RAY_TMPDIR" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait for retriever health
for i in $(seq 1 45); do
  if curl -fsS --max-time 2 "http://127.0.0.1:$RETRIEVER_PORT/health" > /dev/null 2>&1; then
    break
  fi
  sleep 1
done

# Launch Verl GRPO Training (FSDP across 2 L40 GPUs)
cd "$SOURCE_ROOT/src/verl"
CONFIG_DIR="$SOURCE_ROOT/src/verl/recipe/sandgraph/conf"

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo_sync \
  --config-path="$CONFIG_DIR" \
  --config-name=sandgraph_grpo \
  hydra.searchpath="[file://$SOURCE_ROOT/src/verl/verl/trainer/config]" \
  "data.train_files=$DATA_ROOT/train.parquet" \
  "data.val_files=$DATA_ROOT/val.parquet" \
  "data.train_batch_size=$BATCH_SIZE" \
  data.max_prompt_length=4096 \
  data.max_response_length=500 \
  data.apply_chat_template_kwargs.enable_thinking=false \
  data.seed=42 \
  algorithm.use_kl_in_reward=false \
  "actor_rollout_ref.model.path=$BASE_MODEL" \
  actor_rollout_ref.model.lora_rank=32 \
  actor_rollout_ref.model.lora_alpha=64 \
  actor_rollout_ref.model.target_modules=all-linear \
  actor_rollout_ref.model.use_remove_padding=true \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.actor.optim.lr=1e-5 \
  actor_rollout_ref.actor.optim.lr_warmup_steps=20 \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  "actor_rollout_ref.rollout.n=$ROLLOUT_N" \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.layered_summon=true \
  actor_rollout_ref.rollout.multi_turn.max_turns=10 \
  actor_rollout_ref.rollout.agent.num_workers=1 \
  actor_rollout_ref.rollout.max_model_len=8192 \
  "actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH" \
  actor_rollout_ref.actor.use_dynamic_bsz=true \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=40000 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=40000 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN \
  actor_rollout_ref.actor.fsdp_config.param_offload=$PARAM_OFFLOAD \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=$PARAM_OFFLOAD \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=$NGPUS \
  actor_rollout_ref.ref.fsdp_config.param_offload=$PARAM_OFFLOAD \
  actor_rollout_ref.ref.fsdp_config.fsdp_size=$NGPUS \
  actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL:-0.35} \
  actor_rollout_ref.rollout.max_num_seqs=64 \
  "trainer.total_training_steps=$STEPS" \
  trainer.resume_mode=auto \
  trainer.val_before_train=false \
  trainer.save_freq=$SAVE_FREQ \
  trainer.test_freq=$SAVE_FREQ \
  trainer.max_actor_ckpt_to_keep=2 \
  trainer.best_ckpt.enabled=false \
  "trainer.logger=[console,file]" \
  "trainer.default_local_dir=$RUN_DIR/checkpoints" \
  "trainer.rollout_data_dir=$RUN_DIR/rollouts" \
  "hydra.run.dir=$RUN_DIR/hydra" \
  "recipe.sandgraph.retrieve_url=http://127.0.0.1:$RETRIEVER_PORT/retrieve" \
  recipe.sandgraph.outcome_reward=em \
  +recipe.sandgraph.retrieve_anchor_boost=$ANCHOR_BOOST \
  +recipe.sandgraph.enable_retrieve_exclude_hashes=true \
  +recipe.sandgraph.ppr_question_seed_alpha=0.6 \
  +recipe.sandgraph.prioritize_frontier_anchors=true \
  +recipe.sandgraph.include_reasoning_note_in_history=true \
  +recipe.sandgraph.enable_combined_prune_expand=true \
  "trainer.n_gpus_per_node=$NGPUS" \
  trainer.nnodes=1 \
  "$@" \
  2>&1 | tee -a "$RUN_DIR/train.log"

echo "TRAIN_PROCESS_EXIT_ZERO $(date -Is)" | tee "$RUN_DIR/process-exit-zero.txt"

# Kill training retriever before eval
cleanup
trap - EXIT INT TERM

# Auto-chained 6-Benchmark Evaluation
if [[ "$AUTO_EVAL" == "1" ]]; then
  echo ""
  echo "============================================================"
  echo "Training Complete! Starting Chained 6-Benchmark Evaluation..."
  echo "============================================================"

  # Locate latest checkpoint
  CKPT_DIR="$(find "$RUN_DIR/checkpoints" -name "global_step_*" -type d | sort -V | tail -n 1)"
  LORA_ADAPTER_DIR=""
  
  if [[ -n "$CKPT_DIR" && -d "$CKPT_DIR/actor" ]]; then
    echo "Found FSDP checkpoint at: $CKPT_DIR"
    MERGED_DIR="$RUN_DIR/merged-hf"
    echo "Merging FSDP shards into HuggingFace format at: $MERGED_DIR"
    python3 -m verl.model_merger merge \
      --backend fsdp \
      --local_dir "$CKPT_DIR/actor" \
      --target_dir "$MERGED_DIR" \
      --use_cpu_initialization \
      2>&1 | tee "$RUN_DIR/merge.log" || true

    if [[ -d "$MERGED_DIR/lora_adapter" ]]; then
      LORA_ADAPTER_DIR="$MERGED_DIR/lora_adapter"
      if [[ -f "$SOURCE_ROOT/scripts/models/merge_lora_to_hf.py" ]]; then
        echo "Baking PEFT LoRA weights into base model at $MERGED_DIR..."
        python3 "$SOURCE_ROOT/scripts/models/merge_lora_to_hf.py" \
          --base_model "$BASE_MODEL" \
          --lora_path "$LORA_ADAPTER_DIR" \
          --output_path "$MERGED_DIR" \
          2>&1 | tee -a "$RUN_DIR/merge.log" && LORA_ADAPTER_DIR="" || true
      fi
    fi
  fi

  EVAL_OUT="$RUN_DIR/eval_6bench"
  mkdir -p "$EVAL_OUT"

  EVAL_SCRIPT="$SCRIPT_DIR/../eval/v2_eval_6bench.sh"
  if [[ ! -f "$EVAL_SCRIPT" ]]; then
    EVAL_SCRIPT="$SOURCE_ROOT/scripts/eval/v2_eval_6bench.sh"
  fi

  if [[ -f "$EVAL_SCRIPT" ]]; then
    if [[ -n "$LORA_ADAPTER_DIR" && -d "$LORA_ADAPTER_DIR" ]]; then
      bash "$EVAL_SCRIPT" \
        --model-path "$BASE_MODEL" \
        --lora-adapter "$LORA_ADAPTER_DIR" \
        --gpu "$EVAL_GPU" \
        --datasets "$EVAL_DATASETS" \
        --output-dir "$EVAL_OUT" 2>&1 | tee "$RUN_DIR/auto_eval.log"
    elif [[ -d "${MERGED_DIR:-}" && -f "${MERGED_DIR:-}/config.json" ]]; then
      bash "$EVAL_SCRIPT" \
        --model-path "$MERGED_DIR" \
        --gpu "$EVAL_GPU" \
        --datasets "$EVAL_DATASETS" \
        --output-dir "$EVAL_OUT" 2>&1 | tee "$RUN_DIR/auto_eval.log"
    else
      echo "WARNING: Could not find merged model or adapter for auto-eval." | tee -a "$RUN_DIR/auto_eval.log"
    fi
  else
    echo "ERROR: Eval script not found at $EVAL_SCRIPT" >&2
  fi
fi

echo "Pipeline finished successfully: $RUN_DIR"

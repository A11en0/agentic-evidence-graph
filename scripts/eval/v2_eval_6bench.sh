#!/usr/bin/env bash
# ==============================================================================
# v2_eval_6bench.sh: SandGraph v2 6-Benchmark Evaluation Harness (128-Sample Canonical Split)
# Evaluates on 6 standard QA benchmarks:
#   hotpotqa, 2wikimultihopqa, musique, nq, popqa, triviaqa (128 samples each = 768 total)
# Supports standalone merged models or base model + LoRA adapter.
# Emits per-dataset metrics.json and aggregated sandgraph-evaluation-summary.json.
# ==============================================================================
set -euo pipefail

MODEL_PATH=""
LORA_ADAPTER=""
GPU_ID="0"
OUTPUT_DIR=""
DATASETS="hotpotqa 2wikimultihopqa musique nq popqa triviaqa"
DATA_ROOT=""
RETRIEVER_PORT=""
GPU_MEM_UTIL="0.45"
MAX_TURNS="10"
EXTRA_ARGS=""
CONDA_PREFIX_PATH="${CONDA_PREFIX:-}"
BGE_URL="${OPENAI_EMBEDDING_BASE_URL:-http://127.0.0.1:26000/v1}"
NER_URL="${SANDGRAPH_NER_HTTP_URL:-http://127.0.0.1:45001}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-large-en-v1.5}"

usage() {
  cat <<EOF
Usage: $0 [OPTIONS]
Options:
  --model-path PATH       HuggingFace base or merged model path (required)
  --lora-adapter PATH     Optional LoRA adapter directory
  --gpu GPU_ID            CUDA device ID (default: 0)
  --output-dir DIR        Directory to save results (required)
  --datasets LIST         Space/comma-separated benchmark list (default: 6 benchmarks)
  --data-root DIR         Root containing canonical benchmark parquet folders
  --retriever-port PORT   Port for retrieval HTTP server (default: auto)
  --gpu-mem-util FLOAT    vLLM gpu_memory_utilization (default: 0.35)
  --max-turns INT         Agent max turns (default: 10)
  -h, --help              Show this help
EOF
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --lora-adapter) LORA_ADAPTER="$2"; shift 2 ;;
    --gpu) GPU_ID="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --datasets) DATASETS="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --retriever-port) RETRIEVER_PORT="$2"; shift 2 ;;
    --gpu-mem-util) GPU_MEM_UTIL="$2"; shift 2 ;;
    --max-turns) MAX_TURNS="$2"; shift 2 ;;
    --extra-args) EXTRA_ARGS="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "Unknown argument: $1" >&2; usage ;;
  esac
done

[[ -n "$MODEL_PATH" ]] || { echo "ERROR: --model-path is required" >&2; exit 1; }
[[ -n "$OUTPUT_DIR" ]] || { echo "ERROR: --output-dir is required" >&2; exit 1; }

# Locate source directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ROOT="${SANDGRAPH_SOURCE_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
[[ -d "$SOURCE_ROOT/src/verl" ]] || { echo "ERROR: Invalid source root: $SOURCE_ROOT" >&2; exit 1; }

# Locate benchmark data directory if not provided
if [[ -z "$DATA_ROOT" ]]; then
  DATA_ROOT="$SOURCE_ROOT/datasets/graph_r1"
fi
if [[ ! -d "$DATA_ROOT" ]]; then
  echo "ERROR: Could not locate benchmark data root ($DATA_ROOT). Please specify --data-root" >&2
  exit 1
fi

# Normalize datasets (replace commas with spaces)
DATASETS="$(echo "$DATASETS" | tr ',' ' ')"

mkdir -p "$OUTPUT_DIR"
RUN_ROOT="$(cd "$OUTPUT_DIR" && pwd)"
echo "============================================================"
echo "SandGraph v2 6-Benchmark Evaluation"
echo "  Timestamp:    $(date -Is)"
echo "  Host:         $(hostname)"
echo "  GPU:          $GPU_ID"
echo "  Model Path:   $MODEL_PATH"
echo "  LoRA Adapter: ${LORA_ADAPTER:-none}"
echo "  Data Root:    $DATA_ROOT"
echo "  Datasets:     $DATASETS"
echo "  Output Dir:   $RUN_ROOT"
echo "============================================================"

# Environment variables setup
unset PYTORCH_CUDA_ALLOC_CONF
if [[ -n "$CONDA_PREFIX_PATH" ]]; then
  export PATH="$CONDA_PREFIX_PATH/bin:$PATH"
fi
export PYTHONPATH="$SOURCE_ROOT/src/verl:$SOURCE_ROOT${CONDA_PREFIX_PATH:+:${CONDA_PREFIX_PATH}/lib/python3.10/site-packages}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
NGPUS="$(echo "$GPU_ID" | tr ',' '\n' | wc -l)"
export NGPUS
export OPENAI_EMBEDDING_BASE_URL="$BGE_URL"
export SANDGRAPH_NER_HTTP_URL="$NER_URL"
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export RAY_memory_usage_threshold=0.99
export VERL_LOGGING_LEVEL="WARN"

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

# Run per-dataset evaluation
for dataset in $DATASETS; do
  echo ""
  echo ">>> [$(date +%T)] Starting evaluation on: $dataset <<<"
  DATASET_DIR="$DATA_ROOT/$dataset"
  VAL_FILE="$DATASET_DIR/${SPLIT:-val}.parquet"
  if [[ ! -f "$VAL_FILE" ]]; then
    VAL_FILE="$DATASET_DIR/test.parquet"
  fi
  INDEX_PATH="$DATASET_DIR/passage_embedding.parquet"

  if [[ ! -f "$VAL_FILE" ]]; then
    echo "ERROR: Val file missing: $VAL_FILE" >&2
    exit 1
  fi
  if [[ ! -f "$INDEX_PATH" ]]; then
    echo "ERROR: Index file missing: $INDEX_PATH" >&2
    exit 1
  fi

  DATASET_OUT="$RUN_ROOT/$dataset"
  RAW_DIR="$DATASET_OUT/raw"
  HYDRA_DIR="$DATASET_OUT/hydra"
  RAY_TMP="${RAY_TMPDIR:-${TMPDIR:-/tmp}}/e-$$-$dataset"
  mkdir -p "$RAW_DIR" "$HYDRA_DIR" "$RAY_TMP"

  # Pick port
  if [[ -n "$RETRIEVER_PORT" ]]; then
    PORT="$RETRIEVER_PORT"
  else
    PORT=$(find_free_port)
  fi
  export SEARCH_R1_RETRIEVER_URL="http://127.0.0.1:$PORT/retrieve"
  export RAY_TMPDIR="$RAY_TMP"
  export TMPDIR="$RAY_TMP"

  # Launch retrieval http server
  echo "Starting retrieval_http_server on port $PORT..."
  python3 -m src.common.retrieval_http_server \
    --index_path "$INDEX_PATH" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --embedding_model "$EMBEDDING_MODEL" \
    > "$DATASET_OUT/retriever.log" 2>&1 &
  RETRIEVER_PID=$!

  cleanup_retriever() {
    if kill -0 "$RETRIEVER_PID" 2>/dev/null; then
      kill "$RETRIEVER_PID" 2>/dev/null || true
      wait "$RETRIEVER_PID" 2>/dev/null || true
    fi
  }

  # Health check with timeout (allow up to 150s for large indices like NQ/TriviaQA)
  healthy=0
  for i in $(seq 1 150); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
      healthy=1
      break
    fi
    if ! kill -0 "$RETRIEVER_PID" 2>/dev/null; then
      echo "ERROR: Retriever died on startup. See $DATASET_OUT/retriever.log" >&2
      exit 1
    fi
    sleep 1
  done

  if [[ $healthy -ne 1 ]]; then
    echo "ERROR: Retriever health check failed on port $PORT" >&2
    cleanup_retriever
    exit 1
  fi
  echo "Retriever active on port $PORT (PID $RETRIEVER_PID)"

  # Configure LoRA hydra args if applicable
  lora_args=()
  if [[ -n "$LORA_ADAPTER" && -d "$LORA_ADAPTER" ]]; then
    lora_args=(
      "actor_rollout_ref.model.lora_adapter_path=$LORA_ADAPTER"
      "actor_rollout_ref.model.lora_rank=32"
      "actor_rollout_ref.model.lora_alpha=64"
      "actor_rollout_ref.model.target_modules=all-linear"
    )
  fi

  extra_args_array=()
  if [[ -n "$EXTRA_ARGS" ]]; then
    read -r -a extra_args_array <<< "$EXTRA_ARGS"
  fi

  # Run verl val_only
  unset PYTORCH_CUDA_ALLOC_CONF
  CONFIG_DIR="$SOURCE_ROOT/src/verl/recipe/sandgraph/conf"
  PRIORITIZE_FRONTIER="true"
  COMBINED_PRUNE_EXPAND="true"
  if [[ "$MODEL_PATH$OUTPUT_DIR" == *"no-frontier-prioritize"* ]]; then
    PRIORITIZE_FRONTIER="false"
  fi
  if [[ "$MODEL_PATH$OUTPUT_DIR" == *"no-pruned-dag"* ]]; then
    COMBINED_PRUNE_EXPAND="false"
  fi
  echo "Launching Verl val_only for $dataset (prioritize_frontier=$PRIORITIZE_FRONTIER, combined_prune=$COMBINED_PRUNE_EXPAND)..."
  cd "$SOURCE_ROOT/src/verl"
  
  PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo_sync \
    --config-path="$CONFIG_DIR" \
    --config-name=sandgraph_grpo \
    hydra.searchpath="[file://$SOURCE_ROOT/src/verl/verl/trainer/config]" \
    hydra.run.dir="$HYDRA_DIR" \
    hydra.job.chdir=false \
    algorithm.adv_estimator=gpgpo \
    algorithm.use_kl_in_reward=false \
    data.train_files="$VAL_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=500 \
    data.apply_chat_template_kwargs.enable_thinking=false \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.max_model_len=8192 \
    actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEM_UTIL" \
    actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=true \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=false \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    actor_rollout_ref.rollout.max_num_seqs=32 \
    actor_rollout_ref.rollout.enforce_eager=true \
    actor_rollout_ref.rollout.multi_turn.max_turns="$MAX_TURNS" \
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
    +recipe.sandgraph.prioritize_frontier_anchors="$PRIORITIZE_FRONTIER" \
    +recipe.sandgraph.include_reasoning_note_in_history=true \
    +recipe.sandgraph.enable_combined_prune_expand="$COMBINED_PRUNE_EXPAND" \
    +recipe.sandgraph.retrieve_anchor_boost="${RETRIEVE_ANCHOR_BOOST:-0.05}" \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.optim.lr=5e-6 \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.fsdp_config.fsdp_size="$NGPUS" \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    actor_rollout_ref.ref.fsdp_config.fsdp_size="$NGPUS" \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=7000 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=42500 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=42500 \
    trainer.project_name=sandgraph-eval \
    trainer.experiment_name="eval-${dataset}" \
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
    trainer.default_local_dir="$DATASET_OUT/checkpoints" \
    trainer.rollout_data_dir=null \
    ${lora_args[@]+"${lora_args[@]}"} \
    ${extra_args_array[@]+"${extra_args_array[@]}"} \
    2>&1 | tee "$DATASET_OUT/val.log"

  cleanup_retriever
  rm -rf "$RAY_TMP" 2>/dev/null || true

  # Normalization & metric computation
  echo "Normalizing and computing offline metrics for $dataset..."
  python3 -m src.eval.normalize_val_dump \
    --raw-dir "$RAW_DIR" \
    --val-parquet "$VAL_FILE" \
    --output-dir "$DATASET_OUT" || true

  python3 -m src.eval.compute_metrics --run-dir "$DATASET_OUT" || true
done

echo ""
echo "============================================================"
echo "Aggregating 6-Benchmark Summary..."
echo "============================================================"

python3 - <<PY
import json
import glob
from pathlib import Path

run_root = Path(r"""$RUN_ROOT""")
datasets = "$DATASETS".split()

summary = {}
total_n = 0
sum_em = 0.0
sum_f1 = 0.0

for d in datasets:
    metrics_file = run_root / d / "metrics.json"
    if metrics_file.is_file():
        try:
            m = json.loads(metrics_file.read_text(encoding="utf-8"))
            n = m.get("n", 0)
            em = m.get("em", 0.0)
            f1 = m.get("f1", 0.0)
            summary[d] = {"n": n, "em": round(em, 4), "f1": round(f1, 4)}
            total_n += n
            sum_em += em * n
            sum_f1 += f1 * n
        except Exception as e:
            summary[d] = {"error": str(e)}
    else:
        # Fallback check raw validation dump if metrics.json was not generated
        raw_files = list((run_root / d / "raw").glob("*.jsonl"))
        if raw_files:
            try:
                rows = [json.loads(l) for l in raw_files[0].read_text().splitlines() if l.strip()]
                ems = [float(r.get("sandgraph_em", r.get("em", 0.0))) for r in rows]
                f1s = [float(r.get("sandgraph_f1", r.get("f1", 0.0))) for r in rows]
                n = len(rows)
                em = sum(ems) / n if n else 0.0
                f1 = sum(f1s) / n if n else 0.0
                summary[d] = {"n": n, "em": round(em, 4), "f1": round(f1, 4)}
                total_n += n
                sum_em += em * n
                sum_f1 += f1 * n
            except Exception as e:
                summary[d] = {"error": str(e)}
        else:
            summary[d] = {"status": "missing_metrics"}

if total_n > 0:
    summary["_macro_average"] = {
        "n_datasets": len(datasets),
        "total_samples": total_n,
        "mean_em": round(sum(summary[d].get("em", 0.0) for d in datasets if "em" in summary[d]) / len(datasets), 4),
        "mean_f1": round(sum(summary[d].get("f1", 0.0) for d in datasets if "f1" in summary[d]) / len(datasets), 4),
        "micro_em": round(sum_em / total_n, 4),
        "micro_f1": round(sum_f1 / total_n, 4),
    }

out_path = run_root / "sandgraph-evaluation-summary.json"
out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(f"Summary written to {out_path}:")
print(json.dumps(summary, indent=2))
PY

echo ""
echo "All 6-benchmark evaluations completed successfully. Output at: $RUN_ROOT"

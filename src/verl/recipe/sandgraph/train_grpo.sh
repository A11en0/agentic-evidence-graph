#!/usr/bin/env bash
# SandGraph GRPO (verl 0.8 + vLLM). Shared Hydra entry for local / Slurm.
#   cd src/verl && bash recipe/sandgraph/train_grpo.sh
# Topology (Slurm should export these; defaults = 4090 1 node × 4 GPU):
#   NNODES  NGPUS_PER_NODE  (NGPUS is an alias for NGPUS_PER_NODE if unset)
# Extra Hydra overrides: pass as args, e.g. trainer.total_epochs=2
#
# If torch fails with libnvshmem_host.so.3:
#   PIP_USER=0 pip install nvidia-nvshmem-cu12==3.3.20
#
# Entry: python3 -m verl.trainer.main_ppo_sync (val-driven best ckpt; see trainer.best_ckpt)
# setsid bash recipe/sandgraph/train_grpo.sh > recipe/sandgraph/logs/train_grpo_r9.log 2>&1 &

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

# Keep Ray / PyTorch / swanlab temp files out of src/verl (train script cd's there).
SANDGRAPH_RUNTIME_ROOT="${SANDGRAPH_RUNTIME_ROOT:-$HOME/.sandgraph-runtime}"
# Ray opens AF_UNIX sockets, and their full path must stay under 107 bytes.
# A $HOME on a shared filesystem may exceed that limit, so socket-bearing dirs
# default to short node-local /tmp paths.
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray-${USER}}"
export TMPDIR="${TMPDIR:-/tmp/${USER}-sandgraph}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$SANDGRAPH_RUNTIME_ROOT/torchinductor}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-$SANDGRAPH_RUNTIME_ROOT/swanlog}"
# SwanLab: offline + mgt cron sync; set online for in-process upload
export SWANLAB_MODE="${SWANLAB_MODE:-offline}"  # online | local | offline | disabled
mkdir -p "$RAY_TMPDIR" "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$SWANLAB_LOG_DIR" "$SANDGRAPH_RUNTIME_ROOT/mem_profile" 2>/dev/null || true
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export VERL_JOB_UID="${VERL_JOB_UID:-${SLURM_JOB_ID:-$$}}"

export RAY_memory_usage_threshold=0.99

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export SANDGRAPH_REPO_ROOT="${SANDGRAPH_REPO_ROOT:-$(cd ../.. && pwd)}"
export PYTHONPATH="$PWD:$SANDGRAPH_REPO_ROOT"
CONFIG_DIR="$PWD/recipe/sandgraph/conf"

export VERL_LOGGING_LEVEL="INFO"

export WANDB_MODE="${WANDB_MODE:-online}"
# W&B directly connect api.wandb.ai
# export NO_PROXY="${NO_PROXY:+$NO_PROXY,}api.wandb.ai,*.wandb.ai"
export no_proxy="${NO_PROXY}"
# Secrets live in the repo-root .env (gitignored); never hardcode them in tracked files.
if [[ -f "$SANDGRAPH_REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$SANDGRAPH_REPO_ROOT/.env"
  set +a
fi
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT="${WANDB_PROJECT:-sandgraph-grpo}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-sandgraph-gpgpo-qwen3-1.7b-lora32}"
# export WANDB_RUN_ID="ylgt5im2"

export BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
# Qwen3 chat_template: false prefills empty <think></think> (short CoT like Qwen2.5).
export APPLY_CHAT_TEMPLATE_ENABLE_THINKING="${APPLY_CHAT_TEMPLATE_ENABLE_THINKING:-false}"
# 4090 GRPO data (repo datasets/; gitignored).
export TRAIN_FILE="${TRAIN_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/hotpotqa_musique/train.parquet}"
export VAL_FILE="${VAL_FILE:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/hotpotqa_musique/val.parquet}"
export INDEX_PATH="${INDEX_PATH:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1/hotpotqa_musique/passage_embedding.parquet}"
# Ray TaskRunner cwd is not src/verl on a multi-node cluster; make data paths absolute.
if [[ "${TRAIN_FILE}" != /* ]]; then
  export TRAIN_FILE="$PWD/${TRAIN_FILE}"
fi
if [[ "${VAL_FILE}" != /* ]]; then
  export VAL_FILE="$PWD/${VAL_FILE}"
fi
if [[ "${INDEX_PATH}" != /* ]]; then
  export INDEX_PATH="$PWD/${INDEX_PATH}"
fi

NNODES="${NNODES:-1}"
NGPUS_PER_NODE="${NGPUS_PER_NODE:-${NGPUS:-2}}"
NGPUS_TOTAL=$((NNODES * NGPUS_PER_NODE))
export NNODES NGPUS_PER_NODE NGPUS_TOTAL
# Keep NGPUS as per-node alias so older wrappers still work.
export NGPUS="$NGPUS_PER_NODE"

if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then
  if [[ "$NGPUS_PER_NODE" -eq 1 ]]; then
    export CUDA_VISIBLE_DEVICES=0
  else
    export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NGPUS_PER_NODE - 1)))"
  fi
fi

# SandGraph in-process rollout: single Manager + traj.env; HTTP retrieve/NER/BGE only.
# Start the three HTTP services before training (typically a free GPU, e.g. 6):
#   CUDA_VISIBLE_DEVICES=6 vllm serve $EMBEDDING_MODEL --host 127.0.0.1 --port 26000 --runner pooling --max-model-len 512
#   INDEX_PATH=$INDEX_PATH PORT=8010 TOPK=5 bash $SANDGRAPH_REPO_ROOT/src/common/retrieval_launch.sh
#   CUDA_VISIBLE_DEVICES=6 PORT=45001 bash $SANDGRAPH_REPO_ROOT/src/common/ner_launch.sh
export SEARCH_R1_RETRIEVER_URL="${SEARCH_R1_RETRIEVER_URL:-http://127.0.0.1:8010/retrieve}"
export SANDGRAPH_NER_HTTP_URL="${SANDGRAPH_NER_HTTP_URL:-http://127.0.0.1:45001}"
export OPENAI_EMBEDDING_BASE_URL="${OPENAI_EMBEDDING_BASE_URL:-http://127.0.0.1:26000/v1}"
# Build passage index once before first training run (against the same BGE :26000):
#   cd src/verl && python -m src.data.build_passage_index --dataset mixtures
export EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-large-en-v1.5}"

echo "topology NNODES=${NNODES} NGPUS_PER_NODE=${NGPUS_PER_NODE} NGPUS_TOTAL=${NGPUS_TOTAL} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} rollout=inprocess"
echo "data TRAIN_FILE=${TRAIN_FILE} VAL_FILE=${VAL_FILE} INDEX_PATH=${INDEX_PATH}"

# Ray TaskRunner / RewardLoopWorker cwd is not src/verl on a multi-node cluster.
REWARD_FN_PATH="pkg://recipe.sandgraph.outcome_reward"
export RECIPE="${RECIPE:-sandgraph}"
# shellcheck source=./../common/run_dirs.sh
source "$PWD/recipe/common/run_dirs.sh"
ROLLOUT_DATA_DIR="$PWD/$ROLLOUT_DIR"

# Multi-node: slurm exports RAY_ADDRESS after `ray start --head`; hydra passes it to ray.init.
_HYDRA_RAY_ADDRESS="${RAY_ADDRESS:-}"

# Sourced by the Slurm rank script *before* `ray start` so raylets inherit SANDGRAPH_*.
if [[ "${SANDGRAPH_EXPORT_ONLY:-0}" == 1 ]]; then
  return 0 2>/dev/null || exit 0
fi

# Ablation / knob overrides (defaults live in sandgraph_grpo.yaml recipe.sandgraph):
#   algorithm.adv_estimator=gpgpo|gigpo|grpo|rloo|reinforce_plus_plus_baseline|gae
#     gpgpo = GiGPO + process φ on expand; gigpo = outcome-only GiGPO
#   algorithm.grpo_group_scope=traj|step   # step = verl-agent cross-step GRPO/RLOO
#   recipe.sandgraph.gigpo_gamma=0.95 recipe.sandgraph.step_process_lambda=0.5
#   recipe.sandgraph.step_advantage_scope=info|anchor   # info = r29 default
#   recipe.sandgraph.outcome_reward=em|f1
#   recipe.sandgraph.refine_reward_coef=0.1  # AutoRefine cover-EM on last reasoning

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo_sync \
    --config-path="$CONFIG_DIR" \
    --config-name=sandgraph_grpo \
    algorithm.adv_estimator=gpgpo \
    algorithm.grpo_group_scope=step \
    algorithm.use_kl_in_reward=false \
    data.train_files=$TRAIN_FILE \
    data.val_files=$VAL_FILE \
    reward.custom_reward_function.path=$REWARD_FN_PATH \
    data.train_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=500 \
    data.apply_chat_template_kwargs.enable_thinking=$APPLY_CHAT_TEMPLATE_ENABLE_THINKING \
    actor_rollout_ref.model.path=$BASE_MODEL \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.max_model_len=8192 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=-1 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=${PARAM_OFFLOAD:-false} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OPTIMIZER_OFFLOAD:-false} \
    actor_rollout_ref.ref.fsdp_config.param_offload=${REF_PARAM_OFFLOAD:-true} \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    recipe.sandgraph.retrieve_topk=5 \
    recipe.sandgraph.outcome_reward=f1 \
    recipe.sandgraph.answer_reward_coef=1.0 \
    recipe.sandgraph.format_reward_coef=0.1 \
    recipe.sandgraph.refine_reward_coef=0.1 \
    recipe.sandgraph.prune_tool_bonus=0.1 \
    recipe.sandgraph.verify_tool_bonus=0.0 \
    recipe.sandgraph.invalid_action_penalty_coef=1.0 \
    recipe.sandgraph.gigpo_gamma=0.95 \
    recipe.sandgraph.step_process_lambda=0.5 \
    recipe.sandgraph.step_advantage_scope=info \
    recipe.sandgraph.phi_alpha=1.0 \
    recipe.sandgraph.phi_sim=embed \
    recipe.sandgraph.phi_tau=0.4 \
    recipe.sandgraph.phi_hinge=true \
    recipe.sandgraph.ppr_k=3 \
    trainer.project_name=$WANDB_PROJECT \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.rollout_data_dir=$ROLLOUT_DATA_DIR \
    trainer.default_local_dir=$PWD/$CKPT_DIR \
    trainer.n_gpus_per_node=$NGPUS_PER_NODE \
    trainer.nnodes=$NNODES \
    trainer.total_epochs=2 \
    trainer.total_training_steps=200 \
    trainer.test_freq=10 \
    trainer.save_freq=10 \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.val_before_train=false \
    trainer.best_ckpt.enabled=false \
    trainer.logger=['console','swanlab'] \
    trainer.log_lld_metrics=True \
    "${RESUME_HYDRA_ARGS[@]}" \
    actor_rollout_ref.rollout.multi_turn.max_turns=10 \
    actor_rollout_ref.model.lora_rank=0 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=true \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN:-16384} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN:-16384} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN:-16384} \
    ${_HYDRA_RAY_ADDRESS:+"+ray_kwargs.ray_init.address=${_HYDRA_RAY_ADDRESS}"} \
    "$@"
    
    # actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    # actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    # actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \

if [[ "${SANDGRAPH_HOLD_AFTER_EXIT:-1}" == "1" ]]; then
  sleep 200000
fi

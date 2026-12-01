#!/usr/bin/env bash
# Train → export LoRA → sequential eval on the same GPUs.
#
# Required (set by recipe/*/run.sh):
#   RECIPE            graph_r1 | search_r1 | AutoRefine | sandgraph | gigpo | gigpo_search_r1 | igpo | igpo_search_r1 | evograph_r1 | r1_searcher | re_search | tree_grpo | direct_qa
#   TRAIN_SCRIPT      path relative to src/verl
#   EXPERIMENT_NAME
#
# Optional:
#   RUN_TAG                 pin ckpt/rollout (r9). If unset, discover after train.
#   CUDA_VISIBLE_DEVICES    default 0,1; eval reuses this
#   NGPUS                   default 2
#   SKIP_TRAIN=1 SKIP_MERGE=1 SKIP_EVAL=1
#   EVAL_DATASETS=hotpotqa,musique
#   MODEL_EXPORT_ROOT       default ${PWD}/models
#   RESUME_FROM_PATH        forwarded to train
#   GPU_IDLE_TIMEOUT_S      wait after train (default 120)

set -euo pipefail

# Freeze this file at launch. Bash reads by file offset; editing the live
# script during a long train (e.g. adding the train_rc warning) can land the
# post-fit tail in the middle of a string and abort with
#   unexpected EOF while looking for matching `"'
# after GPUs are already idle — skipping merge/eval.
if [[ -z "${_RUN_TRAIN_EVAL_FROZEN:-}" ]]; then
  _snap="${TMPDIR:-/tmp}/run_train_eval.$$.$RANDOM.sh"
  cp -- "${BASH_SOURCE[0]}" "$_snap"
  export _RUN_TRAIN_EVAL_FROZEN=1
  # Snapshot lives in $TMPDIR; remember recipe/common so cwd stays src/verl.
  export _RUN_TRAIN_EVAL_ORIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  exec bash "$_snap"
fi

RECIPE="${RECIPE:?}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:?}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:?}"

_SCRIPT_DIR="${_RUN_TRAIN_EVAL_ORIG_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$_SCRIPT_DIR/../.."
export SANDGRAPH_REPO_ROOT="${SANDGRAPH_REPO_ROOT:-$(cd ../.. && pwd)}"
export PYTHONPATH="${PWD}:${SANDGRAPH_REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NGPUS="${NGPUS:-2}"
export RECIPE EXPERIMENT_NAME
# Tracking.finish() times out so a stuck logger cannot block merge/eval.
export TRACKING_FINISH_TIMEOUT_S="${TRACKING_FINISH_TIMEOUT_S:-120}"
MODEL_EXPORT_ROOT="${MODEL_EXPORT_ROOT:-${PWD}/models}"

echo "============================================"
echo "[run] RECIPE=$RECIPE"
echo "[run] TRAIN_SCRIPT=$TRAIN_SCRIPT"
echo "[run] EXPERIMENT_NAME=$EXPERIMENT_NAME"
echo "[run] RUN_TAG=${RUN_TAG:-<auto after train>}"
echo "[run] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES NGPUS=$NGPUS"
echo "[run] SKIP_TRAIN=${SKIP_TRAIN:-0} SKIP_MERGE=${SKIP_MERGE:-0} SKIP_EVAL=${SKIP_EVAL:-0}"
echo "============================================"

_discover_run_tag() {
  local base="$1"
  if [[ -n "${RUN_TAG:-}" ]]; then
    echo "$RUN_TAG"
    return 0
  fi
  if [[ -f "$base/rollout_run_dir.txt" ]]; then
    basename "$(tr -d '[:space:]' < "$base/rollout_run_dir.txt")"
    return 0
  fi
  local best="" bestn=-1 d n
  shopt -s nullglob
  for d in "$base"/r[0-9]*; do
    [[ -d "$d" ]] || continue
    [[ -f "$d/latest_checkpointed_iteration.txt" ]] || continue
    n="${d##*/r}"
    [[ "$n" =~ ^[0-9]+$ ]] || continue
    if (( n > bestn )); then
      bestn=$n
      best="r$n"
    fi
  done
  shopt -u nullglob
  if [[ -z "$best" ]]; then
    echo "ERROR: cannot discover RUN_TAG under $base (set RUN_TAG=rN)" >&2
    return 1
  fi
  echo "$best"
}

_gpu_used_mib() {
  nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{print $1}'
}

_wait_gpus_quiet() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    sleep 15
    return 0
  fi
  local timeout="${GPU_IDLE_TIMEOUT_S:-120}"
  local threshold="${GPU_IDLE_MIB:-800}"
  local elapsed=0 busy used g
  local -a gpus
  IFS=',' read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
  echo "[run] waiting up to ${timeout}s for GPUs ${CUDA_VISIBLE_DEVICES} to drop below ${threshold} MiB"
  while (( elapsed < timeout )); do
    busy=0
    for g in "${gpus[@]}"; do
      g="${g// /}"
      [[ -n "$g" ]] || continue
      used="$(_gpu_used_mib "$g" || true)"
      if [[ -n "$used" && "$used" -gt "$threshold" ]]; then
        busy=1
        break
      fi
    done
    if [[ "$busy" -eq 0 ]]; then
      echo "[run] GPUs idle after ${elapsed}s"
      return 0
    fi
    sleep 5
    elapsed=$((elapsed + 5))
  done
  echo "[run] WARNING: GPUs still busy after ${timeout}s; eval may OOM" >&2
}

if [[ "${SKIP_TRAIN:-0}" != 1 ]]; then
  if [[ ! -f "$TRAIN_SCRIPT" ]]; then
    echo "ERROR: TRAIN_SCRIPT not found: $TRAIN_SCRIPT" >&2
    exit 1
  fi
  echo "[run] training..."
  # Snapshot the latest ckpt step so a crash during init is not mistaken for
  # "teardown after a finished 200/200" (which would skip to merge/eval).
  _ckpt_before=""
  if [[ -n "${RUN_TAG:-}" ]]; then
    _latest="$PWD/checkpoints/${EXPERIMENT_NAME}/${RUN_TAG}/latest_checkpointed_iteration.txt"
    [[ -f "$_latest" ]] && _ckpt_before="$(tr -d '[:space:]' < "$_latest")"
  fi
  set +e
  bash "$TRAIN_SCRIPT"
  train_rc=$?
  set -e
  if [[ "$train_rc" -ne 0 ]]; then
    _ckpt_after=""
    if [[ -n "${RUN_TAG:-}" ]]; then
      _latest="$PWD/checkpoints/${EXPERIMENT_NAME}/${RUN_TAG}/latest_checkpointed_iteration.txt"
      [[ -f "$_latest" ]] && _ckpt_after="$(tr -d '[:space:]' < "$_latest")"
    fi
    if [[ -z "$_ckpt_after" || "$_ckpt_after" == "$_ckpt_before" ]]; then
      echo "ERROR: train exited $train_rc without writing a newer checkpoint (was '${_ckpt_before:-none}', still '${_ckpt_after:-none}'). Not merge/eval." >&2
      exit "$train_rc"
    fi
    echo "[run] WARNING: train exited $train_rc after fit(); checkpoint advanced ${_ckpt_before:-none} → ${_ckpt_after}. Continuing." >&2
  fi
  _wait_gpus_quiet
fi

CKPT_BASE="$PWD/checkpoints/${EXPERIMENT_NAME}"
RUN_TAG="$(_discover_run_tag "$CKPT_BASE")"
export RUN_TAG
CKPT_RUN="$CKPT_BASE/$RUN_TAG"
if [[ ! -f "$CKPT_RUN/latest_checkpointed_iteration.txt" ]]; then
  echo "ERROR: no latest_checkpointed_iteration.txt in $CKPT_RUN" >&2
  exit 1
fi
STEP="$(tr -d '[:space:]' < "$CKPT_RUN/latest_checkpointed_iteration.txt")"
ACTOR_DIR="$CKPT_RUN/global_step_${STEP}/actor"
OUT="${MODEL_EXPORT_ROOT}/${EXPERIMENT_NAME}/${RUN_TAG}/global_step_${STEP}"
LORA_ADAPTER="$OUT/lora_adapter"

echo "[run] RUN_TAG=$RUN_TAG STEP=$STEP"
echo "[run] ACTOR_DIR=$ACTOR_DIR"
echo "[run] OUT=$OUT"

if [[ "${SKIP_MERGE:-0}" != 1 ]]; then
  ACTOR_DIR="$ACTOR_DIR" OUT="$OUT" bash recipe/common/merge_lora.sh
fi

if [[ "${SKIP_EVAL:-0}" != 1 ]]; then
  if [[ ! -f "$LORA_ADAPTER/adapter_config.json" ]]; then
    echo "ERROR: LORA_ADAPTER missing adapter_config.json: $LORA_ADAPTER" >&2
    exit 1
  fi
  export LORA_ADAPTER
  bash recipe/common/eval_suite.sh
fi

echo "[run] done RECIPE=$RECIPE RUN_TAG=$RUN_TAG STEP=$STEP OUT=$OUT"

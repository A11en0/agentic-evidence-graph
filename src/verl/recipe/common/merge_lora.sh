#!/usr/bin/env bash
# Merge FSDP actor ckpt → HF export under OUT.
#
#   ACTOR_DIR=.../global_step_N/actor OUT=.../global_step_N bash recipe/common/merge_lora.sh
#
# Auto mode (default): detect LoRA cheaply, then merge once (no try/fail traceback).
# Force: MERGE_MODE=lora|full

set -euo pipefail

: "${ACTOR_DIR:?}"
: "${OUT:?}"

MERGE_MODE="${MERGE_MODE:-auto}"

_merge() {
  local -a args=(
    -m verl.model_merger merge
    --backend fsdp
    --local_dir "${ACTOR_DIR}"
    --target_dir "${OUT}"
  )
  if [[ "$1" == lora ]]; then
    args+=(--lora-only)
  fi
  python "${args[@]}"
}

# Cheap LoRA probe: meta file (written by LoRA train) or "lora_A" in rank0 shard keys.
_actor_has_lora() {
  if [[ -f "${ACTOR_DIR}/lora_train_meta.json" ]]; then
    return 0
  fi
  local shard
  shard="$(compgen -G "${ACTOR_DIR}/model_world_size_*_rank_0.pt" | head -n 1 || true)"
  [[ -n "$shard" && -f "$shard" ]] || return 1
  grep -a -q -F 'lora_A' "$shard"
}

mkdir -p "$(dirname "$OUT")"

if [[ "$MERGE_MODE" == lora ]]; then
  _merge lora
  if [[ ! -f "$OUT/lora_adapter/adapter_config.json" ]]; then
    echo "ERROR: MERGE_MODE=lora but missing $OUT/lora_adapter/adapter_config.json" >&2
    exit 1
  fi
  echo "[merge] LoRA adapter=$OUT/lora_adapter"
  exit 0
fi

if [[ "$MERGE_MODE" == full ]]; then
  _merge full
  if [[ ! -f "$OUT/config.json" ]]; then
    echo "ERROR: MERGE_MODE=full but missing $OUT/config.json" >&2
    exit 1
  fi
  echo "[merge] full HF model=$OUT"
  exit 0
fi

# auto
if _actor_has_lora; then
  echo "[merge] detected LoRA in $ACTOR_DIR → --lora-only"
  _merge lora
  if [[ ! -f "$OUT/lora_adapter/adapter_config.json" ]]; then
    echo "ERROR: LoRA merge finished but missing $OUT/lora_adapter/adapter_config.json" >&2
    exit 1
  fi
  echo "[merge] LoRA adapter=$OUT/lora_adapter"
  exit 0
fi

echo "[merge] no LoRA in $ACTOR_DIR → full HF merge"
_merge full
if [[ ! -f "$OUT/config.json" ]]; then
  echo "ERROR: full merge finished but missing $OUT/config.json" >&2
  exit 1
fi
echo "[merge] full HF model=$OUT"

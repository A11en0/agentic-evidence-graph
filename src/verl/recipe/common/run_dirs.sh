#!/usr/bin/env bash
# Source from a train script (cwd = src/verl) after EXPERIMENT_NAME and RECIPE are set.
#
# If RUN_TAG is set (e.g. r9), pin ckpt + rollout to that subdir.
# Otherwise leave the experiment base so verl allocate_rollout_run_dir can create r{N+1}.
#
# Exports: CKPT_DIR ROLLOUT_DIR

if [[ -z "${EXPERIMENT_NAME:-}" ]]; then
  echo "ERROR: EXPERIMENT_NAME must be set before sourcing run_dirs.sh" >&2
  return 1 2>/dev/null || exit 1
fi
if [[ -z "${RECIPE:-}" ]]; then
  echo "ERROR: RECIPE must be set before sourcing run_dirs.sh" >&2
  return 1 2>/dev/null || exit 1
fi

ROLLOUT_BASE="${ROLLOUT_BASE:-recipe/${RECIPE}/logs/rollout}"
if [[ -n "${RUN_TAG:-}" ]]; then
  CKPT_DIR="checkpoints/${EXPERIMENT_NAME}/${RUN_TAG}"
  ROLLOUT_DIR="${ROLLOUT_BASE}/${RUN_TAG}"
else
  CKPT_DIR="checkpoints/${EXPERIMENT_NAME}"
  ROLLOUT_DIR="${ROLLOUT_BASE}"
fi
export CKPT_DIR ROLLOUT_DIR
mkdir -p "$CKPT_DIR" "$ROLLOUT_DIR"

RESUME_HYDRA_ARGS=()
if [[ -n "${RESUME_FROM_PATH:-}" ]]; then
  RESUME_HYDRA_ARGS+=(
    trainer.resume_mode=resume_path
    "trainer.resume_from_path=${RESUME_FROM_PATH}"
  )
else
  RESUME_HYDRA_ARGS+=(trainer.resume_mode="${RESUME_MODE:-disable}")
fi

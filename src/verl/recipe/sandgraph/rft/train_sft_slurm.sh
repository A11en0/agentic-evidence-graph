#!/usr/bin/env bash
# Slurm wrapper for SandGraph RFT SFT (no retrieval).
#
# Qwen3-1.7B on 1×a30 (2×24GB):
#   TRAIN_FILE=$HOME/SandGraph/datasets/rft/rft_sft.parquet \
#   BASE_MODEL=$HOME/models/Qwen/Qwen3-1.7B \
#   EXPERIMENT_NAME=sandgraph-rft-sft-qwen3-1.7b-lora32 RUN_TAG=sft1 \
#     bash src/verl/recipe/sandgraph/rft/train_sft_slurm.sh \
#       --partition=a30 --nodes=1 --gres=gpu:2 \
#       --account=<YOUR_ACCOUNT> --qos=unlimited --job-name=sg-rft-sft-1p7b

#SBATCH --job-name=sandgraph-rft-sft
#SBATCH --partition=a30
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_sft_%j.log
#SBATCH --error=logs/train_sft_%j.log
#SBATCH --export=NONE
#SBATCH --qos=unlimited

set -euo pipefail

_slurm_pass_env() {
  local export_list="NONE" v
  for v in RUN_TAG \
           RESUME_FROM_PATH \
           RESUME_MODE \
           BASE_MODEL \
           EXPERIMENT_NAME \
           TRAIN_FILE \
           TRAIN_HYDRA_OVERRIDES \
           WANDB_RUN_ID \
           WANDB_RESUME \
           WANDB_PROJECT; do
    if [[ -n "${!v:-}" ]]; then
      export_list="${export_list},${v}=${!v}"
    fi
  done
  echo "${export_list}"
}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  _HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  mkdir -p "${_HERE}/logs"
  unset TMPDIR TEMP TMP
  JOB="$(sbatch --export="$(_slurm_pass_env)" --parsable "$@" "${BASH_SOURCE[0]}")"
  echo "Submitted RFT SFT job ${JOB}"
  echo "log: ${_HERE}/logs/train_sft_${JOB}.log"
  exit 0
fi

export USER="${USER:-$(id -un)}"
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
export SANDGRAPH_REPO_ROOT="${SANDGRAPH_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/SandGraph}}"
export SANDGRAPH_SHARE_ROOT="${HOME}/sandgraph"
export SANDGRAPH_RUNTIME_ROOT="${SANDGRAPH_SHARE_ROOT}/runtime"

source /etc/profile.d/modules.sh
export MODULEPATH="/share/modulefiles${MODULEPATH:+:$MODULEPATH}"
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate sandgraph
module load cuda-12.4

# shellcheck source=../../common/slurm_ray_cleanup.sh
source "${SANDGRAPH_REPO_ROOT}/src/verl/recipe/common/slurm_ray_cleanup.sh"
export SLURM_TEARDOWN_DUMP="${SLURM_TEARDOWN_DUMP:-${SANDGRAPH_REPO_ROOT}/src/verl/recipe/sandgraph/rft/logs/teardown_sft_${SLURM_JOB_ID}.log}"
mkdir -p "$(dirname "${SLURM_TEARDOWN_DUMP}")"
slurm_teardown_dump_init
echo "[rft-sft] teardown dump file: ${SLURM_TEARDOWN_DUMP}"

_CLEANUP_REASON="normal"
_CLEANUP_DONE=0
_RANK_SCRIPT=""
_sft_cleanup() {
  if [[ "${_CLEANUP_DONE}" == 1 ]]; then
    return 0
  fi
  _CLEANUP_DONE=1
  trap - EXIT TERM INT
  local reason="${_CLEANUP_REASON:-exit}"
  {
    echo "===== CLEANUP $(date -Is) reason=${reason} pid=$$ role=sft ====="
  } >>"${SLURM_TEARDOWN_DUMP}" 2>/dev/null || true
  sync "${SLURM_TEARDOWN_DUMP}" 2>/dev/null || true
  echo "[rft-sft] teardown reason=${reason}"
  slurm_job_teardown "${reason}" || true
  [[ -n "${_RANK_SCRIPT}" ]] && rm -f "${_RANK_SCRIPT}" || true
}
_sft_on_signal() {
  _CLEANUP_REASON="signal"
  slurm_trap_breadcrumb "${1:-TERM}"
  _sft_cleanup
  exit 143
}
trap '_sft_cleanup' EXIT
trap '_sft_on_signal TERM' TERM
trap '_sft_on_signal INT' INT

export NNODES="${SLURM_NNODES}"
export NGPUS_PER_NODE="${SLURM_GPUS_ON_NODE:-1}"
export NGPUS_PER_NODE="${NGPUS_PER_NODE##*:}"
export NGPUS="$NGPUS_PER_NODE"
export WANDB_MODE=offline
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export NO_PROXY="127.0.0.1,localhost,10.0.0.0/8"
export no_proxy="$NO_PROXY"

export RECIPE=sandgraph
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-sandgraph-rft-sft-qwen3-1.7b-lora32}"
export TRAIN_FILE="${TRAIN_FILE:-${SANDGRAPH_REPO_ROOT}/datasets/rft/rft_sft.parquet}"
export BASE_MODEL="${BASE_MODEL:-${HOME}/models/Qwen/Qwen3-1.7B}"

unset TMPDIR TEMP TMP
/usr/bin/mkdir -p \
  "/tmp/${USER}/sandgraph-rft-sft-${SLURM_JOB_ID}/tmp" \
  "${SANDGRAPH_RUNTIME_ROOT}/torchinductor" \
  "${SANDGRAPH_RUNTIME_ROOT}/wandb" \
  "${SANDGRAPH_RUNTIME_ROOT}/hydra" \
  "${SANDGRAPH_RUNTIME_ROOT}/triton" \
  "${SANDGRAPH_RUNTIME_ROOT}/tiktoken"
export TMPDIR="/tmp/${USER}/sandgraph-rft-sft-${SLURM_JOB_ID}/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export TORCHINDUCTOR_CACHE_DIR="${SANDGRAPH_RUNTIME_ROOT}/torchinductor"
export WANDB_DIR="${SANDGRAPH_RUNTIME_ROOT}/wandb"
export TRITON_CACHE_DIR="${SANDGRAPH_RUNTIME_ROOT}/triton"
export TIKTOKEN_CACHE_DIR="${SANDGRAPH_RUNTIME_ROOT}/tiktoken"

_head_host="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n1)"
export MASTER_ADDR="${_head_host}"
export MASTER_PORT="${MASTER_PORT:-$((29500 + SLURM_JOB_ID % 1000))}"

echo "rft SFT: nnodes=${NNODES} gpus_per_node=${NGPUS_PER_NODE} master=${MASTER_ADDR}:${MASTER_PORT}"
echo "model BASE_MODEL=${BASE_MODEL} EXPERIMENT_NAME=${EXPERIMENT_NAME} RUN_TAG=${RUN_TAG:-}"

_run_train() {
  cd "${SANDGRAPH_REPO_ROOT}/src/verl"
  /usr/bin/bash "${SANDGRAPH_REPO_ROOT}/src/verl/recipe/sandgraph/rft/train_sft.sh"
}

if [[ "${NNODES}" -eq 1 ]]; then
  set +e
  _run_train
  _rc=$?
  set -e
  if [[ "${_rc}" -eq 0 ]]; then
    _CLEANUP_REASON="normal"
  else
    _CLEANUP_REASON="train_rc_${_rc}"
  fi
  exit "${_rc}"
fi

_RANK_SCRIPT="/tmp/${USER}/sandgraph-rft-sft-${SLURM_JOB_ID}/rank.sh"
/usr/bin/cat > "${_RANK_SCRIPT}" <<EOF
#!/usr/bin/bash
set -euo pipefail
export HOME="${HOME}"
export USER="${USER}"
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:\${PATH:-}"
source /etc/profile.d/modules.sh
export MODULEPATH="/share/modulefiles\${MODULEPATH:+:\$MODULEPATH}"
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate sandgraph
module load cuda-12.4
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export TMPDIR="${TMPDIR}"
export TEMP="${TEMP}"
export TMP="${TMP}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR}"
export WANDB_DIR="${WANDB_DIR}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR}"
mkdir -p "\${TMPDIR}" "\${TORCHINDUCTOR_CACHE_DIR}" "\${WANDB_DIR}" "\${TRITON_CACHE_DIR}" "\${TIKTOKEN_CACHE_DIR}"
echo "rank=\${SLURM_PROCID} host=\$(hostname) cuda=\${CUDA_VISIBLE_DEVICES:-unset}"
export NNODES="${NNODES}"
export NGPUS_PER_NODE="${NGPUS_PER_NODE}"
export NGPUS="${NGPUS}"
export MASTER_ADDR="${MASTER_ADDR}"
export MASTER_PORT="${MASTER_PORT}"
export BASE_MODEL="${BASE_MODEL:-}"
export TRAIN_FILE="${TRAIN_FILE}"
export SANDGRAPH_REPO_ROOT="${SANDGRAPH_REPO_ROOT}"
export SANDGRAPH_RUNTIME_ROOT="${SANDGRAPH_RUNTIME_ROOT}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME}"
export RECIPE="${RECIPE}"
export RUN_TAG="${RUN_TAG:-}"
export RESUME_FROM_PATH="${RESUME_FROM_PATH:-}"
export RESUME_MODE="${RESUME_MODE:-}"
export TRAIN_HYDRA_OVERRIDES="${TRAIN_HYDRA_OVERRIDES:-}"
export WANDB_MODE="${WANDB_MODE}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-}"
export WANDB_RESUME="${WANDB_RESUME:-}"
export WANDB_PROJECT="${WANDB_PROJECT:-sandgraph-grpo}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_PROXY="${NO_PROXY}"
export no_proxy="${no_proxy}"
[[ -n "\${RUN_TAG}" ]] || unset RUN_TAG
[[ -n "\${RESUME_FROM_PATH}" ]] || unset RESUME_FROM_PATH
[[ -n "\${RESUME_MODE}" ]] || unset RESUME_MODE
[[ -n "\${WANDB_RUN_ID}" ]] || unset WANDB_RUN_ID
[[ -n "\${WANDB_RESUME}" ]] || unset WANDB_RESUME
[[ -n "\${BASE_MODEL}" ]] || unset BASE_MODEL
cd "${SANDGRAPH_REPO_ROOT}/src/verl"
/usr/bin/bash "${SANDGRAPH_REPO_ROOT}/src/verl/recipe/sandgraph/rft/train_sft.sh"
EOF
chmod +x "${_RANK_SCRIPT}"
set +e
srun --kill-on-bad-exit=1 --wait=20 \
  --nodes="${SLURM_NNODES}" --ntasks-per-node=1 \
  --export=ALL \
  /usr/bin/bash "${_RANK_SCRIPT}"
_srun_rc=$?
set -e
if [[ "${_srun_rc}" -eq 0 ]]; then
  _CLEANUP_REASON="normal"
else
  _CLEANUP_REASON="srun_rc_${_srun_rc}"
fi
exit "${_srun_rc}"

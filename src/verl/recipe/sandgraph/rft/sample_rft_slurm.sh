#!/usr/bin/env bash
# Slurm wrapper for RFT sampling (val_only over train parquet).
# Multi-node: same Ray srun pattern as train_grpo_slurm_multi.sh.
#
# HTTP sidecar must be up (retrieve + NER + embed):
#   bash src/verl/recipe/sandgraph/train_grpo_slurm_http.sh
#
# Pass A (full train, n=4) on 1×a30:
#   BASE_MODEL=$HOME/models/Qwen/Qwen3-1.7B \
#   EXPERIMENT_NAME=sandgraph-rft-qwen3-1.7b RFT_N=4 \
#     bash src/verl/recipe/sandgraph/rft/sample_rft_slurm.sh \
#       --partition=a30 --nodes=1 --gres=gpu:2 \
#       --account=<YOUR_ACCOUNT> --qos=unlimited --job-name=sg-rft-n4
#
# Qwen3-4B on 2×a40 (1 GPU/node):
#   BASE_MODEL=$HOME/models/Qwen/Qwen3-4B \
#   EXPERIMENT_NAME=sandgraph-rft-qwen3-4b RFT_N=4 \
#     bash src/verl/recipe/sandgraph/rft/sample_rft_slurm.sh \
#       --partition=a40 --nodes=2 --gres=gpu:1 \
#       --account=<YOUR_ACCOUNT> --qos=unlimited --job-name=sg-rft-4b-n4
#
# Pass B (failed subset, n=8):
#   VAL_FILE=$SANDGRAPH_REPO_ROOT/datasets/rft/train_failed.parquet \
#   RFT_N=8 RFT_TAG=n8 \
#     bash src/verl/recipe/sandgraph/rft/sample_rft_slurm.sh \
#       --partition=a30 --nodes=1 --gres=gpu:2 \
#       --account=<YOUR_ACCOUNT> --qos=unlimited --job-name=sg-rft-n8

#SBATCH --job-name=sandgraph-rft-sample
#SBATCH --partition=a30
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --output=logs/sample_rft_%j.log
#SBATCH --error=logs/sample_rft_%j.log
#SBATCH --export=NONE
#SBATCH --qos=unlimited

set -euo pipefail

_slurm_pass_env() {
  local export_list="NONE" v val
  for v in RUN_TAG RFT_N RFT_TAG VAL_BATCH_SIZE BASE_MODEL LORA_ADAPTER EXPERIMENT_NAME \
           VAL_FILE TRAIN_FILE INDEX_PATH OUTPUT_DIR CONDA_ENV \
           EVAL_GPU_MEMORY_UTILIZATION MAX_MODEL_LEN; do
    if [[ -n "${!v:-}" ]]; then
      val="${!v}"
      val="${val//,/;}"
      export_list="${export_list},${v}=${val}"
    fi
  done
  echo "${export_list}"
}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  _HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  mkdir -p "${_HERE}/logs"
  unset TMPDIR TEMP TMP
  JOB="$(sbatch --export="$(_slurm_pass_env)" --parsable "$@" "${BASH_SOURCE[0]}")"
  echo "Submitted RFT sample job ${JOB}"
  echo "log: ${_HERE}/logs/sample_rft_${JOB}.log"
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
export CONDA_ENV="${CONDA_ENV:-sandgraph}"
conda activate "${CONDA_ENV}"
module load cuda-12.4

# shellcheck source=../../common/slurm_ray_cleanup.sh
source "${SANDGRAPH_REPO_ROOT}/src/verl/recipe/common/slurm_ray_cleanup.sh"
export SLURM_TEARDOWN_DUMP="${SLURM_TEARDOWN_DUMP:-${SANDGRAPH_REPO_ROOT}/src/verl/recipe/sandgraph/rft/logs/teardown_sample_${SLURM_JOB_ID}.log}"
mkdir -p "$(dirname "${SLURM_TEARDOWN_DUMP}")"
slurm_teardown_dump_init
echo "[rft-sample] teardown dump file: ${SLURM_TEARDOWN_DUMP}"

_CLEANUP_REASON="normal"
_CLEANUP_DONE=0
_RANK_SCRIPT=""
_sample_cleanup() {
  if [[ "${_CLEANUP_DONE}" == 1 ]]; then
    return 0
  fi
  _CLEANUP_DONE=1
  trap - EXIT TERM INT
  local reason="${_CLEANUP_REASON:-exit}"
  {
    echo "===== CLEANUP $(date -Is) reason=${reason} pid=$$ ====="
  } >>"${SLURM_TEARDOWN_DUMP}" 2>/dev/null || true
  sync "${SLURM_TEARDOWN_DUMP}" 2>/dev/null || true
  echo "[rft-sample] ray teardown reason=${reason}"
  slurm_job_teardown "${reason}" || true
  [[ -n "${_RANK_SCRIPT}" ]] && rm -f "${_RANK_SCRIPT}" || true
}
_sample_on_signal() {
  _CLEANUP_REASON="signal"
  slurm_trap_breadcrumb "${1:-TERM}"
  _sample_cleanup
  exit 143
}
trap '_sample_cleanup' EXIT
trap '_sample_on_signal TERM' TERM
trap '_sample_on_signal INT' INT

unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export NO_PROXY="127.0.0.1,localhost,10.0.0.0/8"
export no_proxy="$NO_PROXY"
export WANDB_MODE=disabled
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

export NNODES="${SLURM_NNODES}"
export NGPUS_PER_NODE="${SLURM_GPUS_ON_NODE:-1}"
export NGPUS_PER_NODE="${NGPUS_PER_NODE##*:}"
export NGPUS="$NGPUS_PER_NODE"
export NGPUS_TOTAL=$((NNODES * NGPUS_PER_NODE))
_endpoint="${SANDGRAPH_HTTP_ENDPOINT:-${SANDGRAPH_RUNTIME_ROOT}/http_endpoint.env}"
if [[ -z "${SANDGRAPH_HTTP_IP:-}" ]]; then
  if [[ ! -f "${_endpoint}" ]]; then
    echo "HTTP sidecar not ready: missing ${_endpoint}" >&2
    echo "Start it with: bash ${SANDGRAPH_REPO_ROOT}/src/verl/recipe/sandgraph/train_grpo_slurm_http.sh" >&2
    exit 1
  fi
  # shellcheck source=/dev/null
  source "${_endpoint}"
fi
if [[ -z "${SANDGRAPH_HTTP_IP:-}" ]]; then
  echo "SANDGRAPH_HTTP_IP unset after reading ${_endpoint}" >&2
  exit 1
fi
export SEARCH_R1_RETRIEVER_URL="${SEARCH_R1_RETRIEVER_URL:-http://${SANDGRAPH_HTTP_IP}:8010/retrieve}"
export SANDGRAPH_NER_HTTP_URL="${SANDGRAPH_NER_HTTP_URL:-http://${SANDGRAPH_HTTP_IP}:45001}"
export OPENAI_EMBEDDING_BASE_URL="${OPENAI_EMBEDDING_BASE_URL:-http://${SANDGRAPH_HTTP_IP}:26000/v1}"

export BASE_MODEL="${BASE_MODEL:-${HOME}/models/Qwen/Qwen3-1.7B}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-sandgraph-rft-qwen3-1.7b}"
export VAL_FILE="${VAL_FILE:-${SANDGRAPH_REPO_ROOT}/datasets/graph_r1/hotpotqa_musique/train.parquet}"
export TRAIN_FILE="${TRAIN_FILE:-$VAL_FILE}"
export INDEX_PATH="${INDEX_PATH:-$(dirname "$VAL_FILE")/passage_embedding.parquet}"
export RFT_N="${RFT_N:-4}"
[[ -n "${LORA_ADAPTER:-}" ]] || unset LORA_ADAPTER

unset TMPDIR TEMP TMP
srun --nodes="${SLURM_NNODES}" --ntasks-per-node=1 \
  /usr/bin/mkdir -p \
    "/tmp/${USER}/sandgraph-rft-${SLURM_JOB_ID}/tmp" \
    "/tmp/${USER}/torchinductor-rft-${SLURM_JOB_ID}"

export RAY_TMPDIR="/tmp/${USER}/sandgraph-rft-${SLURM_JOB_ID}"
export TMPDIR="${RAY_TMPDIR}/tmp"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/${USER}/torchinductor-rft-${SLURM_JOB_ID}"

_ray_port=6379
_head_host="$(hostname)"
_head_ip="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^10\.' | head -1 || true)"
if [[ -z "${_head_ip}" ]]; then
  _head_ip="$(hostname -i | awk '{print $1}')"
fi
export RAY_ADDRESS="${_head_ip}:${_ray_port}"

echo "[rft-sample] host=${_head_host} ip=${_head_ip} job=${SLURM_JOB_ID} n=${RFT_N}"
echo "[rft-sample] nnodes=${NNODES} gpus_per_node=${NGPUS_PER_NODE} gpus_total=${NGPUS_TOTAL}"
echo "[rft-sample] BASE_MODEL=${BASE_MODEL} VAL_FILE=${VAL_FILE}"
echo "[rft-sample] http retrieve=${SEARCH_R1_RETRIEVER_URL} ner=${SANDGRAPH_NER_HTTP_URL}"
echo "[rft-sample] RAY_ADDRESS=${RAY_ADDRESS} EVAL_GPU_MEMORY_UTILIZATION=${EVAL_GPU_MEMORY_UTILIZATION:-0.6}"

_RANK_SCRIPT="${SANDGRAPH_RUNTIME_ROOT}/.ray_rank_rft_${SLURM_JOB_ID}.sh"
cat > "${_RANK_SCRIPT}" <<EOF
#!/usr/bin/bash
set -euo pipefail
export USER="\${USER:-\$(id -un)}"
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:\${PATH:-}"
source /etc/profile.d/modules.sh
export MODULEPATH="/share/modulefiles\${MODULEPATH:+:\$MODULEPATH}"
source "\${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
module load cuda-12.4
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export RAY_TMPDIR="${RAY_TMPDIR}"
export TMPDIR="${TMPDIR}"
export TEMP="${TEMP}"
export TMP="${TMP}"
mkdir -p "\${RAY_TMPDIR}/tmp" "${TORCHINDUCTOR_CACHE_DIR}"
echo "rank=\${SLURM_PROCID} host=\$(hostname) cuda=\${CUDA_VISIBLE_DEVICES:-unset}"
export RAY_ADDRESS="${RAY_ADDRESS}"
export NNODES="${NNODES}"
export NGPUS_PER_NODE="${NGPUS_PER_NODE}"
export NGPUS="${NGPUS}"
export NGPUS_TOTAL="${NGPUS_TOTAL}"
export BASE_MODEL="${BASE_MODEL}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME}"
export RFT_N="${RFT_N}"
export RFT_TAG="${RFT_TAG:-}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-}"
export EVAL_GPU_MEMORY_UTILIZATION="${EVAL_GPU_MEMORY_UTILIZATION:-}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
export LORA_ADAPTER="${LORA_ADAPTER:-}"
export VAL_FILE="${VAL_FILE}"
export TRAIN_FILE="${TRAIN_FILE}"
export INDEX_PATH="${INDEX_PATH}"
export OUTPUT_DIR="${OUTPUT_DIR:-}"
export SANDGRAPH_REPO_ROOT="${SANDGRAPH_REPO_ROOT}"
export SANDGRAPH_RUNTIME_ROOT="${SANDGRAPH_RUNTIME_ROOT}"
export VLLM_USE_V1="${VLLM_USE_V1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR}"
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export WANDB_MODE=disabled
export NO_PROXY="${NO_PROXY}"
export no_proxy="${no_proxy}"
export SANDGRAPH_HTTP_IP="${SANDGRAPH_HTTP_IP}"
export SEARCH_R1_RETRIEVER_URL="${SEARCH_R1_RETRIEVER_URL}"
export SANDGRAPH_NER_HTTP_URL="${SANDGRAPH_NER_HTTP_URL}"
export OPENAI_EMBEDDING_BASE_URL="${OPENAI_EMBEDDING_BASE_URL}"
[[ -n "\${RFT_TAG}" ]] || unset RFT_TAG
[[ -n "\${VAL_BATCH_SIZE}" ]] || unset VAL_BATCH_SIZE
[[ -n "\${EVAL_GPU_MEMORY_UTILIZATION}" ]] || unset EVAL_GPU_MEMORY_UTILIZATION
[[ -n "\${MAX_MODEL_LEN}" ]] || unset MAX_MODEL_LEN
[[ -n "\${LORA_ADAPTER}" ]] || unset LORA_ADAPTER
[[ -n "\${OUTPUT_DIR}" ]] || unset OUTPUT_DIR

# shellcheck source=../../common/slurm_ray_cleanup.sh
source "${SANDGRAPH_REPO_ROOT}/src/verl/recipe/common/slurm_ray_cleanup.sh"
export SLURM_TEARDOWN_DUMP="${SANDGRAPH_REPO_ROOT}/src/verl/recipe/sandgraph/rft/logs/teardown_sample_${SLURM_JOB_ID}_rank\${SLURM_PROCID}.log"
mkdir -p "\$(dirname "\${SLURM_TEARDOWN_DUMP}")"
slurm_teardown_dump_init
echo "[rft-sample] rank=\${SLURM_PROCID} teardown dump=\${SLURM_TEARDOWN_DUMP}"

_CLEANUP_REASON="normal"
_CLEANUP_DONE=0
_rank_cleanup() {
  if [[ "\${_CLEANUP_DONE}" == 1 ]]; then
    return 0
  fi
  _CLEANUP_DONE=1
  trap - EXIT TERM INT
  local reason="\${_CLEANUP_REASON:-exit}"
  {
    echo "===== CLEANUP \$(date -Is) reason=\${reason} pid=\$\$ rank=\${SLURM_PROCID} ====="
  } >>"\${SLURM_TEARDOWN_DUMP}" 2>/dev/null || true
  sync "\${SLURM_TEARDOWN_DUMP}" 2>/dev/null || true
  echo "[rft-sample] rank=\${SLURM_PROCID} teardown reason=\${reason}"
  slurm_job_teardown "\${reason}" || true
}
_rank_on_signal() {
  _CLEANUP_REASON="signal"
  slurm_trap_breadcrumb "\${1:-TERM}"
  _rank_cleanup
  exit 143
}
trap '_rank_cleanup' EXIT
trap '_rank_on_signal TERM' TERM
trap '_rank_on_signal INT' INT

_saved_pwd="\$(pwd)"
SANDGRAPH_EXPORT_ONLY=1 source "${SANDGRAPH_REPO_ROOT}/src/verl/recipe/sandgraph/rft/sample_rft.sh"
unset SANDGRAPH_EXPORT_ONLY
cd "\${_saved_pwd}"
echo "[rft-sample] PYTHONPATH=\${PYTHONPATH}"

_wait_http() {
  local url="\$1" name="\$2"
  local elapsed=0
  while (( elapsed < 120 )); do
    if curl -fsS -o /dev/null --max-time 2 "\$url" 2>/dev/null; then
      echo "http ready \${name} \${url}"
      return 0
    fi
    sleep 2
    elapsed=\$((elapsed + 2))
  done
  echo "timeout waiting for \${name} \${url}" >&2
  return 1
}

if [[ "\${SLURM_PROCID}" -eq 0 ]]; then
  _wait_http "http://${SANDGRAPH_HTTP_IP}:26000/health" embed
  _wait_http "http://${SANDGRAPH_HTTP_IP}:8010/health" retrieve
  _wait_http "http://${SANDGRAPH_HTTP_IP}:45001/health" ner
  ray start --head --node-ip-address="${_head_ip}" --port="${_ray_port}" \\
    --num-gpus="${NGPUS_PER_NODE}" --disable-usage-stats --dashboard-host=127.0.0.1
  python - <<'PY'
import os, time, ray
addr = os.environ["RAY_ADDRESS"]
want_nodes = int(os.environ["NNODES"])
want_gpus = int(os.environ["NGPUS_TOTAL"])
ray.init(address=addr)
try:
    for i in range(60):
        n = sum(
            1
            for node in ray.nodes()
            if node.get("Alive") and float(node.get("Resources", {}).get("GPU", 0) or 0) >= 1
        )
        gpus = float(ray.cluster_resources().get("GPU", 0) or 0)
        print(f"ray gpu nodes={n}/{want_nodes} gpus={gpus:g}/{want_gpus} try={i}", flush=True)
        if n >= want_nodes and gpus + 1e-6 >= want_gpus:
            break
        time.sleep(2)
    else:
        raise SystemExit(f"Ray cluster not ready: gpu_nodes<{want_nodes} or GPUs<{want_gpus}")
    print("cluster_resources", ray.cluster_resources(), flush=True)
finally:
    ray.shutdown()
PY
  ray status || true
  cd "${SANDGRAPH_REPO_ROOT}/src/verl"
  export PYTHONPATH="\${PWD}:${SANDGRAPH_REPO_ROOT}\${PYTHONPATH:+:\$PYTHONPATH}"
  set +e
  bash "${SANDGRAPH_REPO_ROOT}/src/verl/recipe/sandgraph/rft/sample_rft.sh"
  sample_rc=\$?
  set -e
  if [[ "\${sample_rc}" -eq 0 ]]; then
    _CLEANUP_REASON="normal"
  else
    _CLEANUP_REASON="sample_rc_\${sample_rc}"
  fi
  echo "rank=0 sampler exit \${sample_rc}"
  exit "\${sample_rc}"
else
  _joined=0
  for _try in \$(seq 1 40); do
    if ray start --address="${RAY_ADDRESS}" --num-gpus="\${NGPUS_PER_NODE}" --disable-usage-stats; then
      _joined=1
      break
    fi
    echo "rank=\${SLURM_PROCID} ray start retry \${_try}"
    sleep 3
  done
  if [[ "\${_joined}" -ne 1 ]]; then
    echo "rank=\${SLURM_PROCID} failed to join \${RAY_ADDRESS}" >&2
    _CLEANUP_REASON="join_failed"
    exit 1
  fi
  echo "rank=\${SLURM_PROCID} joined \${RAY_ADDRESS}, waiting for head to stop"
  _seen_ray=0
  while true; do
    if ray status >/dev/null 2>&1; then
      _seen_ray=1
    elif [[ "\${_seen_ray}" -eq 1 ]]; then
      echo "rank=\${SLURM_PROCID} ray gone, exiting 0"
      _CLEANUP_REASON="ray_gone"
      exit 0
    fi
    sleep 5
  done
fi
EOF
chmod +x "${_RANK_SCRIPT}"

set +e
srun --kill-on-bad-exit=1 --wait=20 \
  --nodes="${SLURM_NNODES}" --ntasks-per-node=1 \
  /usr/bin/bash "${_RANK_SCRIPT}"
_srun_rc=$?
set -e

if [[ "${_srun_rc}" -eq 0 ]]; then
  _CLEANUP_REASON="normal"
else
  _CLEANUP_REASON="srun_rc_${_srun_rc}"
fi
echo "[rft-sample] srun exit ${_srun_rc}"
exit "${_srun_rc}"

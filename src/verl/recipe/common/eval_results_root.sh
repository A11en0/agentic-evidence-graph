# Resolve eval results root from BASE_MODEL (or EVAL_RESULTS_ROOT override).
#
#   Qwen3-1.7B → results/results-qwen3-1.7b
#   Qwen3-8B   → results/results-qwen3-8b
#
# Usage (in recipe/*/evaluate.sh):
#   # shellcheck source=../common/eval_results_root.sh
#   source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common/eval_results_root.sh"
#   OUTPUT_DIR="${OUTPUT_DIR:-$(eval_results_root)/${DATASET_NAME}/<recipe>/${TAG}}"
#
# Suite / slurm: set EVAL_RESULTS_ROOT to override; do NOT rely on OUTPUT_DIR
# (eval_suite.sh unsets OUTPUT_DIR so each dataset can rebuild the leaf path).

eval_results_root() {
  local root base slug
  if [[ -n "${EVAL_RESULTS_ROOT:-}" ]]; then
    echo "${EVAL_RESULTS_ROOT}"
    return 0
  fi
  root="${SANDGRAPH_REPO_ROOT:-}"
  if [[ -z "${root}" ]]; then
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
  fi
  base="$(basename "${BASE_MODEL:-Qwen3-8B}")"
  # Qwen3-1.7B / Qwen2.5-7B-Instruct → lowercase slug
  slug="$(printf '%s' "${base}" | tr '[:upper:]' '[:lower:]')"
  echo "${root}/results/results-${slug}"
}

#!/usr/bin/env bash
# Sequential val_only over datasets. Inherits CUDA_VISIBLE_DEVICES / NGPUS / LORA_ADAPTER.
#
#   RECIPE=graph_r1 LORA_ADAPTER=.../lora_adapter bash recipe/common/eval_suite.sh
#   # Full-FT: empty LORA_ADAPTER + EVAL_RESULT_TAG (slurm_eval_impl sets both)
#   RECIPE=AutoRefine LORA_ADAPTER= EVAL_RESULT_TAG=..._n500 bash recipe/common/eval_suite.sh
#   EVAL_DATASETS=hotpotqa,musique  # optional subset
#
# Dataset / retrieve overrides (not hard-coded to graph_r1 :801x):
#   EVAL_DATASETS_ROOT         absolute dir holding <ds>/{test.parquet,passage_embedding.parquet}
#                              default: <repo>/datasets/graph_r1
#   EVAL_HYPERGRAPH_ROOT       optional dir of Graph-R1/EvoGraph packs (n500: .../expr/test500)
#   EVAL_RETRIEVE_PORT_BASE    absolute first port (= 2wikimultihopqa); default 8011
#                              → 8011–8017 official; 8021–8027 = n500 fleet on same host
#   EVAL_RETRIEVE_PORT_OFFSET  legacy alias: BASE = 8011 + OFFSET (prefer BASE)
#   EVAL_RETRIEVER_HOST        default: 127.0.0.1 (slurm sets to HTTP sidecar IP)
#
# Continues after a dataset failure; exits non-zero if any failed.

set -euo pipefail

RECIPE="${RECIPE:?}"
# Empty LORA_ADAPTER = full-FT (merged HF in BASE_MODEL); require a results tag.
LORA_ADAPTER="${LORA_ADAPTER-}"
if [[ -z "${LORA_ADAPTER}" && -z "${EVAL_RESULT_TAG:-}" ]]; then
  echo "ERROR: need LORA_ADAPTER or EVAL_RESULT_TAG (full-FT)" >&2
  exit 1
fi

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$_SCRIPT_DIR/../.."
export SANDGRAPH_REPO_ROOT="${SANDGRAPH_REPO_ROOT:-$(cd ../.. && pwd)}"
export PYTHONPATH="${PWD}:${SANDGRAPH_REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

EVAL_SH="recipe/${RECIPE}/evaluate.sh"
if [[ ! -f "$EVAL_SH" ]]; then
  echo "ERROR: missing $EVAL_SH" >&2
  exit 1
fi

EVAL_DATASETS_ROOT="${EVAL_DATASETS_ROOT:-$SANDGRAPH_REPO_ROOT/datasets/graph_r1}"
EVAL_RETRIEVER_HOST="${EVAL_RETRIEVER_HOST:-127.0.0.1}"

_eval_retrieve_port_base() {
  if [[ -n "${EVAL_RETRIEVE_PORT_BASE:-}" ]]; then
    echo "${EVAL_RETRIEVE_PORT_BASE}"
  else
    echo $((8011 + ${EVAL_RETRIEVE_PORT_OFFSET:-0}))
  fi
}

_eval_retrieve_port() {
  local base delta
  base="$(_eval_retrieve_port_base)"
  case "$1" in
    2wikimultihopqa) delta=0 ;;
    hotpotqa) delta=1 ;;
    musique) delta=2 ;;
    nq) delta=3 ;;
    popqa) delta=4 ;;
    triviaqa) delta=5 ;;
    bamboogle) delta=6 ;;
    *) echo ""; return 0 ;;
  esac
  echo $((base + delta))
}

_retriever_url() {
  local port
  port="$(_eval_retrieve_port "$1")"
  [[ -n "$port" ]] || { echo ""; return 0; }
  echo "http://${EVAL_RETRIEVER_HOST}:${port}/retrieve"
}

_hypergraph_complete() {
  local root="$1"
  [[ -f "$root/kv_store_entities.json" && -f "$root/corpus_entity.npy" ]]
}

_hypergraph_dir() {
  # Prefer EVAL_HYPERGRAPH_ROOT when provided.
  local ds="$1"
  local -a candidates=()
  local root

  if [[ -n "${EVAL_HYPERGRAPH_ROOT:-}" ]]; then
    candidates+=(
      "${EVAL_HYPERGRAPH_ROOT}/graph_r1_test500_${ds}_qwen3-32b"
      "${EVAL_HYPERGRAPH_ROOT}/graph_r1_${ds}_qwen3-32b"
      "${EVAL_HYPERGRAPH_ROOT}/${ds}"
    )
  fi

  for root in "${candidates[@]}"; do
    if _hypergraph_complete "$root"; then
      echo "$root"
      return 0
    fi
  done
  echo ""
}

case "$RECIPE" in
  graph_r1 | evograph_r1)
    # Graph-R1 / EvoGraph tables omit bamboogle
    DEFAULT_DATASETS="2wikimultihopqa,hotpotqa,musique,nq,popqa,triviaqa"
    ;;
  *)
    # SandGraph / Search-R1 / …: seven packs (bamboogle included)
    DEFAULT_DATASETS="2wikimultihopqa,hotpotqa,musique,nq,popqa,triviaqa,bamboogle"
    ;;
esac

EVAL_DATASETS="${EVAL_DATASETS:-$DEFAULT_DATASETS}"
NGPUS="${NGPUS:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NGPUS
export LORA_ADAPTER
[[ -n "${EVAL_RESULT_TAG:-}" ]] && export EVAL_RESULT_TAG

echo "============================================"
echo "[eval_suite] RECIPE=$RECIPE"
echo "[eval_suite] LORA_ADAPTER=${LORA_ADAPTER:-<none full-FT>}"
echo "[eval_suite] EVAL_RESULT_TAG=${EVAL_RESULT_TAG:-<unset>}"
echo "[eval_suite] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES NGPUS=$NGPUS"
echo "[eval_suite] EVAL_DATASETS=$EVAL_DATASETS"
echo "[eval_suite] EVAL_DATASETS_ROOT=$EVAL_DATASETS_ROOT"
echo "[eval_suite] EVAL_HYPERGRAPH_ROOT=${EVAL_HYPERGRAPH_ROOT:-<auto>}"
echo "[eval_suite] EVAL_RETRIEVER_HOST=$EVAL_RETRIEVER_HOST"
echo "[eval_suite] EVAL_RETRIEVE_PORT_BASE=$(_eval_retrieve_port_base) (2wiki…bamboogle +0…+6)"
# shellcheck source=eval_results_root.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/eval_results_root.sh"
echo "[eval_suite] EVAL_RESULTS_ROOT=$(eval_results_root) (from BASE_MODEL=${BASE_MODEL:-<unset>})"
echo "============================================"

failed=()
skipped=()
IFS=',' read -r -a _datasets <<< "$EVAL_DATASETS"
for ds in "${_datasets[@]}"; do
  ds="${ds// /}"
  [[ -n "$ds" ]] || continue
  val_file="${EVAL_DATASETS_ROOT}/${ds}/test.parquet"
  if [[ ! -f "$val_file" ]]; then
    echo "[eval_suite] SKIP $ds (missing $val_file)"
    skipped+=("$ds")
    continue
  fi

  extra_env=(
    "VAL_FILE=$val_file"
    "TRAIN_FILE=$val_file"
    "LORA_ADAPTER=$LORA_ADAPTER"
    "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    "NGPUS=$NGPUS"
  )

  case "$RECIPE" in
    graph_r1)
      hg="$(_hypergraph_dir "$ds")"
      if [[ -z "$hg" || ! -d "$hg" ]]; then
        echo "[eval_suite] SKIP $ds (hypergraph missing: $hg)"
        skipped+=("$ds")
        continue
      fi
      extra_env+=("GRAPH_R1_HYPERGRAPH_DIR=$hg")
      ;;
    evograph_r1)
      hg="$(_hypergraph_dir "$ds")"
      if [[ -z "$hg" || ! -d "$hg" ]]; then
        echo "[eval_suite] SKIP $ds (hypergraph missing: $hg)"
        skipped+=("$ds")
        continue
      fi
      extra_env+=("EVOGRAPH_R1_HYPERGRAPH_DIR=$hg")
      # corpus websearch (TOOL_ENV=all|websearch|...) shares Search-R1 POST /retrieve
      url="$(_retriever_url "$ds")"
      if [[ -n "$url" ]]; then
        extra_env+=(
          "SEARCH_R1_RETRIEVER_URL=$url"
          "WEBSEARCH_BACKEND=${WEBSEARCH_BACKEND:-corpus}"
        )
      fi
      ;;
    direct_qa)
      extra_env+=("PROMPT_VARIANT=${PROMPT_VARIANT:-r1}")
      ;;
    *)
      url="$(_retriever_url "$ds")"
      if [[ -z "$url" ]]; then
        echo "[eval_suite] SKIP $ds (no retriever URL mapping)"
        skipped+=("$ds")
        continue
      fi
      extra_env+=(
        "SEARCH_R1_RETRIEVER_URL=$url"
        "AUTOREFINE_RETRIEVER_URL=$url"
        "IGPO_RETRIEVER_URL=$url"
      )
      if [[ "$RECIPE" == sandgraph ]]; then
        extra_env+=("INDEX_PATH=${EVAL_DATASETS_ROOT}/${ds}/passage_embedding.parquet")
      fi
      ;;
  esac

  echo "---------- eval $ds ----------"
  set +e
  env -u EXPERIMENT_NAME -u OUTPUT_DIR -u HYDRA_RUN_DIR -u HYDRA_RUN_TAG \
    "${extra_env[@]}" \
    bash "$EVAL_SH"
  rc=$?
  set -e
  if [[ "$rc" -ne 0 ]]; then
    echo "[eval_suite] FAIL $ds exit=$rc"
    failed+=("$ds")
  else
    echo "[eval_suite] OK $ds"
  fi
done

if [[ "${#skipped[@]}" -gt 0 ]]; then
  echo "[eval_suite] skipped: ${skipped[*]}"
fi
if [[ "${#failed[@]}" -gt 0 ]]; then
  echo "[eval_suite] failed: ${failed[*]}" >&2
  exit 1
fi
echo "[eval_suite] all requested datasets finished"

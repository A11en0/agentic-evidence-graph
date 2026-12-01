## Overview

**SandGraph** trains language models with online prunable bipartite working graphs and graph-potential guided policy optimization (GPGPO) for multi-hop question answering.

### Repository Layout
- `src/pipeline/` — Online bipartite working-graph environment (`graph_env.py`), dual-seed PPR & graph utilities (`graph_utils.py`), and prompt/action parser (`prompt.py`)
- `src/common/` — Dense retrieval HTTP client/server, BGE embedding client & truncation adapter, spaCy NER service
- `src/eval/` — Canonical evaluation normalization & EM/F1/retrieval metrics
- `src/data/` — Dataset preparation & passage index builders
- `src/verl/` — Customized `verl` RL engine with `recipe/sandgraph/` (and shared `recipe/common/`)
- `scripts/train/` — Standalone training & ablation launch scripts (e.g., `train_3b_v2.sh`)
- `scripts/eval/` — 6-benchmark canonical evaluation harness (`v2_eval_6bench.sh`)

## Quick Start

1. Create environment
``` bash
cd agentic-evidence-graph

conda create -n sandgraph python=3.10 -y
conda activate sandgraph
pip install torch --index-url https://download.pytorch.org/whl/cu121
PIP_USER=0 pip install -e "./src/verl[vllm]"
PIP_USER=0 pip install -r requirements.txt
python -m spacy download en_core_web_trf
```

2. Prepare Graph-R1 datasets under ``datasets/graph_r1/``
``` bash
# Single-source JSON bundles + train mix (hotpotqa_musique)
python -m src.data.prepare_graph_r1 --all
python -m src.data.prepare_graph_r1_mix
# Dense index (needs BGE pooling server)
python -m src.data.build_passage_index --dataset hotpotqa_musique --skip-chunking
# Also index each eval corpus you need, e.g. --dataset musique
# verl RL parquet (co-located under each bundle)
python -m src.data.export_graph_r1_parquet --all
```

3. Start http services
``` bash
export EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-large-en-v1.5}"
export INDEX_PATH="${INDEX_PATH:-$PWD/datasets/graph_r1/hotpotqa_musique/passage_embedding.parquet}"

# BGE pooling (:26000)
CUDA_VISIBLE_DEVICES=7 vllm serve $EMBEDDING_MODEL --host 127.0.0.1 --port 26000 --runner pooling --max-model-len 512

# Dense retrieve (:8010)
INDEX_PATH=$INDEX_PATH PORT=8010 TOPK=5 bash src/common/retrieval_launch.sh

# NER (:45001)
CUDA_VISIBLE_DEVICES=7 PORT=45001 bash src/common/ner_launch.sh
```

4. Train SandGraph
``` bash
# Option A: Standalone training launcher (auto-starts local retriever and chains 6-bench eval)
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}" \
EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-large-en-v1.5}" \
  bash scripts/train/train_3b_v2.sh 0,1,2,3

# Option B: Direct recipe entrypoint
cd src/verl
NGPUS=2 CUDA_VISIBLE_DEVICES=0,1 BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}" EXPERIMENT_NAME=sandgraph-gpgpo-qwen2.5-3b-it \
  setsid bash recipe/sandgraph/train_grpo.sh > recipe/sandgraph/logs/train.log 2>&1 &
```

5. Evaluate SandGraph
``` bash
# 6-benchmark evaluation harness
bash scripts/eval/v2_eval_6bench.sh \
  --model-path /path/to/merged-hf \
  --data-root "$PWD/datasets/graph_r1" \
  --output-dir "$PWD/results/eval_6bench"

# Or single-dataset recipe entrypoint
cd src/verl
VAL_FILE=$PWD/../datasets/graph_r1/hotpotqa/test.parquet \
  LORA_ADAPTER=.../lora_adapter \
  bash recipe/sandgraph/evaluate.sh
```

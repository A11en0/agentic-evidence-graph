# SandGraph GRPO (verl 0.8)

Vendored [verl](https://github.com/verl-project/verl) + SandGraph recipe for multi-hop QA GRPO training.

Upstream pin: see [`VENDOR.txt`](VENDOR.txt).

## Layout

```
src/verl/
├── verl/                 # vendored verl 0.8 runtime
├── recipe/sandgraph/     # SandGraph agent, tools, reward, configs, train scripts
└── VENDOR.txt
```

Business logic (`LocalGraphEnv`, prompts) lives in repo-root `src/pipeline/` and is imported at runtime.

## Quick start

### 1. Environment

Python **3.10**. Use a dedicated conda env ``sandgraph`` (do not mix with Search-R1 veRL 0.1).

```bash
# From repo root
conda create -n sandgraph python=3.10 -y
conda activate sandgraph
pip install torch --index-url https://download.pytorch.org/whl/cu121
PIP_USER=0 pip install -e "./src/verl[vllm]"
PIP_USER=0 pip install -r requirements.txt
python -m spacy download en_core_web_trf
```

`pip install -e "./src/verl[vllm]"` pulls in **TransferQueue** (required for SandGraph sync GRPO). `requirements.txt` pins it again for safety.

If you see `ImportError: libnvshmem_host.so.3`, nvshmem was installed to `~/.local` instead of conda. Re-run with `PIP_USER=0 pip install -r requirements.txt`.

If you see `No module named 'transfer_queue'`, install `TransferQueue==0.1.7` (SandGraph recipe forces `transfer_queue.enable=true` in sync mode).

Ensure repo-root `.env` has `EMBEDDING_MODEL` (HF id or local path for BGE).

### 2. Data

```bash
# From repo root, with conda activate sandgraph
# Graph-R1 JSON: unique QA context passages (sentence-pack only if > BGE 510)
python -m src.data.prepare_graph_r1 --all
python -m src.data.prepare_graph_r1_mix

# verl parquet: train + val + test → datasets/graph_r1/<bundle>/
python -m src.data.export_graph_r1_parquet --all
# or one bundle:
python -m src.data.export_graph_r1_parquet --dataset hotpotqa_musique

# Offline corpus embedding (corpus rows are already retrieval-sized)
CUDA_VISIBLE_DEVICES=0 python -m src.data.build_passage_index \
  --dataset hotpotqa_musique
# optional: --force to rebuild; --embed-truncate-tokens 512
```

### 3. Train

Edit exports at the top of `recipe/sandgraph/train_grpo.sh`, then:

```bash
cd src/verl
bash recipe/sandgraph/train_grpo.sh
```

### 5. Eval

`bash recipe/sandgraph/evaluate.sh` (val_only, same GenerationManager as training; writes `predictions.json` / `metrics.json`).

## Design notes

- **Rollout**: policy LLM via verl + vLLM inside the trainer (no separate Qwen ``vllm serve``).
- **Sidecars** (start before train/eval): BGE ``:26000``, retrieve ``POST /retrieve``, NER ``:45001`` — see root ``README.md`` §3 and ``train_grpo.sh`` comments.
- **Prefetch**: resident CPU Ray actors call those HTTP services; CPU env workers apply graph updates.
- **Passage index**: built offline via ``build_passage_index.py`` (against the same BGE); training loads ``passage_embedding.parquet``.
- **Tools**: ``seed`` / ``expand`` / ``prune`` / ``answer`` → prefetch + env workers → ``src/pipeline/graph_env.py``.
- **Reward**: EM via ``recipe/sandgraph/outcome_reward.py`` (``custom_reward_function``).

Entry scripts: ``recipe/sandgraph/train_grpo.sh``, ``recipe/sandgraph/evaluate.sh``.

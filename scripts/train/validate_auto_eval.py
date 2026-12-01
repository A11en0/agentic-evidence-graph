"""CPU-only completeness checks for the training launcher's exported model and evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _require_file(path: Path) -> None:
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty artifact: {path}")


def validate_model(root: Path, checkpoint: Path) -> None:
    _require_file(root / "config.json")
    json.loads((root / "config.json").read_text())
    indexes = list(root.glob("*.index.json"))
    if indexes:
        for index in indexes:
            weights = json.loads(index.read_text()).get("weight_map") or {}
            if not weights:
                raise ValueError(f"Empty model weight index: {index}")
            for shard in set(weights.values()):
                _require_file(root / shard)
    else:
        weights = [root / "model.safetensors", root / "pytorch_model.bin"]
        if not any(p.is_file() and p.stat().st_size for p in weights):
            raise ValueError(f"Missing model weights: {root}")

    adapter = root / "lora_adapter"
    if adapter.is_dir() or (checkpoint / "lora_train_meta.json").is_file():
        _require_file(adapter / "adapter_config.json")
        json.loads((adapter / "adapter_config.json").read_text())
        _require_file(adapter / "adapter_model.safetensors")


def validate_results(root: Path) -> None:
    summary = root / "sandgraph-evaluation-summary.json"
    _require_file(summary)
    data = json.loads(summary.read_text())
    for dataset in ("hotpotqa", "2wikimultihopqa", "musique", "nq", "popqa", "triviaqa"):
        metrics = data.get(dataset) or {}
        if metrics.get("error") or metrics.get("status") or int(metrics.get("n", 0)) <= 0:
            raise ValueError(f"Incomplete evaluation for {dataset}: {metrics}")
        for key in ("em", "f1"):
            score = float(metrics[key])
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"Invalid {key} for {dataset}: {score}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("model", "results"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.kind == "model":
        if args.checkpoint is None:
            parser.error("model validation requires --checkpoint")
        validate_model(args.root, args.checkpoint)
    else:
        validate_results(args.root)

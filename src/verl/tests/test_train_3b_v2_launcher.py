"""Exercise launcher argv, artifact checks and failure codes with no training processes."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ROOT / "scripts/train/train_3b_v2.sh"


@pytest.fixture
def launch(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    source = tmp_path / "explicit-source"
    (source / "src/verl").mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir()
    log = tmp_path / "calls.jsonl"
    stub = '''
import json, os, runpy, sys
from pathlib import Path
args = sys.argv[1:]
program = Path(sys.argv[0]).name
with open(os.environ["CALL_LOG"], "a") as f:
    f.write(json.dumps({"program": program, "args": args, "cwd": os.getcwd(),
                        "turn_env": os.getenv("SANDGRAPH_TURN_PENALTY")}) + "\\n")
fault = os.getenv("FAULT", "")
if program == "bash":
    if fault == "eval": sys.exit(43)
    root = Path(args[args.index("--output-dir") + 1])
    root.mkdir(parents=True, exist_ok=True)
    if fault != "missing_results":
        datasets = "hotpotqa 2wikimultihopqa musique nq popqa triviaqa".split()
        (root / "sandgraph-evaluation-summary.json").write_text(json.dumps({d: {"n": 128, "em": .5, "f1": .6} for d in datasets}))
elif "verl.trainer.main_ppo_sync" in args:
    if fault == "train": sys.exit(37)
    if fault != "no_checkpoint":
        root = Path(next(a.split("=", 1)[1] for a in args if a.startswith("trainer.default_local_dir="))) / "global_step_25/actor"
        root.mkdir(parents=True)
        if os.getenv("WITH_ADAPTER", "1") == "1":
            (root / "lora_train_meta.json").write_text('{"rank":32}')
elif "verl.model_merger" in args:
    if fault == "merge": sys.exit(41)
    root = Path(args[args.index("--target_dir") + 1])
    root.mkdir()
    (root / "config.json").write_text("{}")
    if fault != "missing_weights": (root / "model.safetensors").write_bytes(b"weights")
    if os.getenv("WITH_ADAPTER", "1") == "1" and fault != "missing_adapter":
        adapter = root / "lora_adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text("{}")
        (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
elif args and args[0].endswith("validate_auto_eval.py"):
    sys.argv = args
    runpy.run_path(args[0], run_name="__main__")
'''
    for name in ("python3", "bash"):
        path = bin_dir / name
        path.write_text(f"#!{sys.executable}\n" + stub)
        path.chmod(0o755)
    for name, body in {"curl": "exit 0", "ss": "exit 0", "shuf": "echo 18500",
                       "date": "echo 2026-11-06", "git": "echo test-source-sha"}.items():
        path = bin_dir / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def run(*args, **overrides):
        env = {k: v for k, v in os.environ.items() if k not in (
            "TURN_PENALTY", "SANDGRAPH_TURN_PENALTY", "RAY_TMPDIR", "TMPDIR",
        )}
        env.update(PATH=str(bin_dir) + os.pathsep + env["PATH"], CONDA_PREFIX=str(tmp_path),
                   BASE_MODEL=str(tmp_path / "base"), EMBEDDING_MODEL="test-embedding",
                   SANDGRAPH_RUNTIME_ROOT=str(tmp_path / "runtime"), RUN_NAME="test",
                   DATA_ROOT=str(data), CALL_LOG=str(log), SANDGRAPH_SOURCE_ROOT=str(source))
        env.update(overrides)
        result = subprocess.run(["/bin/bash", str(LAUNCHER), "2,3", *args], env=env,
                                text=True, capture_output=True, timeout=20)
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls

    return run


@pytest.mark.parametrize("prefix", ["+", "++", ""])
def test_source_root_gpu_consumption_and_cli_penalty_precedence(launch, prefix):
    override = prefix + "recipe.sandgraph.turn_penalty=0.02"
    result, calls = launch(override, AUTO_EVAL="0", TURN_PENALTY="0.04")
    assert result.returncode == 0, result.stderr
    train = next(row for row in calls if "verl.trainer.main_ppo_sync" in row["args"])
    assert train["cwd"].endswith("explicit-source/src/verl")
    assert train["turn_env"] is None
    assert "2,3" not in train["args"]
    assert [arg for arg in train["args"] if "recipe.sandgraph.turn_penalty=" in arg] == [override]


def test_default_source_root_is_launcher_checkout(launch):
    result, calls = launch(AUTO_EVAL="0", SANDGRAPH_SOURCE_ROOT="")
    assert result.returncode == 0, result.stderr
    train = next(row for row in calls if "verl.trainer.main_ppo_sync" in row["args"])
    assert Path(train["cwd"]) == ROOT / "src/verl"


def test_explicit_reward_environment_is_preserved(launch):
    result, calls = launch(AUTO_EVAL="0", SANDGRAPH_TURN_PENALTY="0.05")
    assert result.returncode == 0, result.stderr
    train = next(row for row in calls if "verl.trainer.main_ppo_sync" in row["args"])
    assert train["turn_env"] == "0.05"


def test_caller_turn_penalty_becomes_config_default(launch):
    result, calls = launch(AUTO_EVAL="0", TURN_PENALTY="0.03")
    assert result.returncode == 0, result.stderr
    train = next(row for row in calls if "verl.trainer.main_ppo_sync" in row["args"])
    assert "+recipe.sandgraph.turn_penalty=0.03" in train["args"]
    assert train["turn_env"] is None


@pytest.mark.parametrize("with_adapter", ["0", "1"])
def test_auto_eval_loads_exported_adapter_when_present(launch, with_adapter):
    result, calls = launch(WITH_ADAPTER=with_adapter)
    assert result.returncode == 0, result.stderr
    evaluation = next(row for row in calls if row["program"] == "bash")
    assert ("--lora-adapter" in evaluation["args"]) == (with_adapter == "1")
    if with_adapter == "1":
        assert evaluation["args"][evaluation["args"].index("--lora-adapter") + 1].endswith("/merged-hf/lora_adapter")


@pytest.mark.parametrize("fault, code", [
    ("train", 37), ("merge", 41), ("eval", 43), ("no_checkpoint", 1),
    ("missing_weights", 1), ("missing_adapter", 1), ("missing_results", 1),
])
def test_auto_eval_errors_are_not_swallowed(launch, fault, code):
    result, _ = launch(FAULT=fault)
    assert result.returncode == code, result.stdout + result.stderr


def test_export_validation_requires_every_weight_shard(tmp_path):
    validate_model = runpy.run_path(str(ROOT / "scripts/train/validate_auto_eval.py"))["validate_model"]

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"layer.0": "model-01.safetensors", "layer.1": "model-02.safetensors"},
    }))
    (tmp_path / "model-01.safetensors").write_bytes(b"weights")
    with pytest.raises(ValueError, match="model-02"):
        validate_model(tmp_path, tmp_path / "checkpoint")
    (tmp_path / "model-02.safetensors").write_bytes(b"weights")
    validate_model(tmp_path, tmp_path / "checkpoint")


def test_evaluation_summary_requires_all_six_benchmarks(tmp_path):
    validate_results = runpy.run_path(str(ROOT / "scripts/train/validate_auto_eval.py"))["validate_results"]

    (tmp_path / "sandgraph-evaluation-summary.json").write_text(json.dumps({
        "hotpotqa": {"n": 128, "em": .5, "f1": .6},
    }))
    with pytest.raises(ValueError, match="2wikimultihopqa"):
        validate_results(tmp_path)

"""outcome_reward=f1 must reach the scorer module (incl. file-path clones)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from recipe.sandgraph.config import apply_sandgraph_recipe


def _load_reward_clone():
    path = Path(__file__).resolve().parents[1] / "outcome_reward.py"
    spec_name = f"sandgraph_reward_clone_{os.getpid()}"
    spec = importlib.util.spec_from_file_location(spec_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_file_path_clone_gets_f1_after_apply() -> None:
    clone = _load_reward_clone()
    assert clone.ANSWER_METRIC == "em"
    apply_sandgraph_recipe(overrides={"outcome_reward": "f1"}, log=False, reward_modules=[clone])
    assert clone.ANSWER_METRIC == "token-f1"

    out = clone.compute_score(
        "x",
        "",
        ["Kate Rooney Mara"],
        extra_info={
            "sandgraph_terminal": True,
            "loop_exit_reason": "answer",
            "pred_answer": "Kate Mara",
        },
    )
    assert out["answer_metric"] == "token-f1"
    assert abs(float(out["f1"]) - 0.8) < 1e-9
    assert abs(float(out["answer_score"]) - 0.8) < 1e-9
    assert abs(float(out["answer_reward"]) - 0.8) < 1e-9
    assert abs(float(out["em"]) - 0.0) < 1e-9
    # Soft F1 + format consolation (answer_score < 1).
    assert abs(float(out["score"]) - 0.9) < 1e-9


def test_package_module_also_synced() -> None:
    import recipe.sandgraph.outcome_reward as reward

    apply_sandgraph_recipe(overrides={"outcome_reward": "f1"}, log=False)
    assert reward.ANSWER_METRIC == "token-f1"
    apply_sandgraph_recipe(overrides={"outcome_reward": "em"}, log=False)
    assert reward.ANSWER_METRIC == "em"


if __name__ == "__main__":
    test_file_path_clone_gets_f1_after_apply()
    test_package_module_also_synced()
    print("ok")

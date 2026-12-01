#!/usr/bin/env python3
# Copyright (c) SandGraph contributors.
"""Filter RFT rollouts (EM=1, effective prune, valid format) → SFT parquet.

Each accepted trajectory becomes one SFT row per policy step::

    messages = prompt_messages + [{role: assistant, content: generation}]

Examples::

  # mgt 上不要用系统 python3.6；先 conda activate sandgraph
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate sandgraph
  cd src/verl
  python -m recipe.sandgraph.rft.export_rft_parquet \\
    --dumps results/rft/.../n4 \\
    --out datasets/rft/rft_sft.parquet \\
    --train-parquet datasets/graph_r1/hotpotqa_musique/train.parquet \\
    --failed-ids datasets/rft/failed_uids.txt \\
    --failed-parquet datasets/rft/train_failed.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_VERL_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _VERL_ROOT.parents[1]
for _p in (_VERL_ROOT, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from recipe.sandgraph.rollout_metrics import (  # noqa: E402
    count_invalid_parse_steps,
    parse_rollout_key,
    trajectory_has_effective_prune,
)
from src.eval.metrics.qa_metrics import sample_em  # noqa: E402


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if hasattr(value, "tolist"):
        try:
            return list(value.tolist())
        except TypeError:
            return []
    return []


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                yield obj
            if i % 1000 == 0:
                print(f"[export_rft] {path.name} scanned {i} lines", flush=True)


def _iter_dump_files(dump: Path) -> list[Path]:
    if dump.is_file():
        return [dump]
    files: list[Path] = []
    files.extend(sorted(dump.glob("*.jsonl")))
    files.extend(sorted(dump.glob("*_grpo_groups.json")))
    pred = dump / "predictions.json"
    if pred.is_file():
        files.append(pred)
    raw = dump / "raw"
    if raw.is_dir():
        files.extend(sorted(raw.glob("*.jsonl")))
    return files


def _prompt_uid(row: dict[str, Any], extra: dict[str, Any]) -> str:
    index = extra.get("rft_index", extra.get("index", row.get("rft_index")))
    if index is not None and str(index).strip() != "":
        return f"idx:{index}"
    qid = extra.get("rft_question_id") or extra.get("question_id") or row.get("rft_question_id")
    if qid is not None and str(qid).strip():
        return f"qid:{qid}"
    uid = extra.get("rft_uid") or extra.get("uid") or row.get("uid") or row.get("key")
    parsed = parse_rollout_key(str(uid or row.get("key") or ""))
    sample = str(parsed.get("sample_uid") or "").strip()
    return f"uid:{sample}" if sample else "uid:unknown"


def _session_key(row: dict[str, Any], extra: dict[str, Any], prompt_uid: str) -> tuple[str, int]:
    session = extra.get("rft_session_id", extra.get("session_id", row.get("rft_session_id")))
    if session is None:
        parsed = parse_rollout_key(str(row.get("uid") or row.get("key") or ""))
        session = parsed.get("session_id", 0)
    try:
        session_id = int(session)
    except (TypeError, ValueError):
        session_id = 0
    return prompt_uid, session_id


def _assistant_generation(assistant: Any) -> str:
    if isinstance(assistant, dict):
        for key in ("generation", "content"):
            text = assistant.get(key)
            if isinstance(text, str) and text.strip():
                return text
        return ""
    return str(assistant or "")


def _step_messages(step: dict[str, Any]) -> list[dict[str, str]] | None:
    prompts = [dict(m) for m in _as_list(step.get("prompt_messages")) if isinstance(m, dict)]
    generation = _assistant_generation(step.get("assistant"))
    if not prompts or not generation.strip():
        return None
    messages: list[dict[str, str]] = []
    for message in prompts:
        role = str(message.get("role") or "").strip()
        content = message.get("content")
        if role not in ("system", "user") or not isinstance(content, str) or not content.strip():
            continue
        messages.append({"role": role, "content": content})
    if not any(m["role"] == "user" for m in messages):
        return None
    messages.append({"role": "assistant", "content": generation})
    return messages


def _traj_from_row(row: dict[str, Any]) -> dict[str, Any] | None:
    extra = _as_dict(row.get("extra_fields"))
    state_steps = _as_list(row.get("rft_state_steps")) or _as_list(extra.get("sandgraph_state_steps")) or _as_list(
        row.get("sandgraph_state_steps")
    )
    trajectory = _as_list(row.get("rft_trajectory")) or _as_list(extra.get("sandgraph_trajectory")) or _as_list(
        row.get("sandgraph_trajectory")
    )
    if not state_steps and not trajectory:
        return None

    reward_extra = _as_dict(extra.get("reward_extra_info"))
    gold = row.get("gts", row.get("gold_answer"))
    pred = str(row.get("pred_answer") or extra.get("pred_answer") or "").strip()
    acc = row.get("em", reward_extra.get("em"))
    try:
        em = float(acc) if acc is not None else sample_em(pred, gold)
    except (TypeError, ValueError):
        em = sample_em(pred, gold)
    structure = row.get("structure_format", reward_extra.get("structure_format"))
    try:
        structure_ok = float(structure) >= 1.0
    except (TypeError, ValueError):
        structure_ok = str(extra.get("loop_exit_reason") or row.get("loop_exit_reason") or "") == "answer"

    prompt_uid = _prompt_uid(row, {**extra, **{k: row.get(k) for k in row if str(k).startswith("rft_")}})
    return {
        "prompt_uid": prompt_uid,
        "session_key": _session_key(row, extra, prompt_uid),
        "question": str(extra.get("sandgraph_question") or row.get("question") or ""),
        "dataset": str(extra.get("sandgraph_corpus_dataset") or row.get("dataset") or ""),
        "pred_answer": pred,
        "gold_answer": gold,
        "em": em,
        "structure_ok": structure_ok,
        "state_steps": [dict(s) for s in state_steps if isinstance(s, dict)],
        "trajectory": [dict(s) for s in trajectory if isinstance(s, dict)],
    }


def _from_grpo_groups(payload: Any) -> list[dict[str, Any]]:
    groups = payload.get("groups") if isinstance(payload, dict) else payload
    if not isinstance(groups, list):
        return []
    rows: list[dict[str, Any]] = []
    for group in groups:
        members = group.get("members") if isinstance(group, dict) else group
        if not isinstance(members, list):
            continue
        for member in members:
            if not isinstance(member, dict):
                continue
            extra = _as_dict(member.get("extra_fields"))
            row = {
                **member,
                "rft_state_steps": member.get("sandgraph_state_steps") or extra.get("sandgraph_state_steps"),
                "rft_trajectory": member.get("sandgraph_trajectory") or extra.get("sandgraph_trajectory"),
                "pred_answer": member.get("pred_answer"),
                "gts": member.get("gold_answer", member.get("gts")),
                "em": (member.get("metrics") or {}).get("em") if isinstance(member.get("metrics"), dict) else member.get("em"),
            }
            traj = _traj_from_row(row)
            if traj is not None:
                rows.append(traj)
    return rows


def _keep_traj(traj: dict[str, Any]) -> dict[str, Any]:
    """Drop rejected payloads so a 30G dump does not sit in RAM."""
    reason = reject_reason(traj)
    if reason is None:
        traj["reject"] = None
        return traj
    return {
        "prompt_uid": traj["prompt_uid"],
        "session_key": traj["session_key"],
        "em": traj.get("em"),
        "reject": reason,
    }


def _iter_file_trajs(path: Path):
    if path.suffix == ".jsonl":
        for row in _iter_jsonl(path):
            traj = _traj_from_row(row)
            if traj is not None:
                yield traj
        return
    payload = _json_load(path)
    if path.name.endswith("_grpo_groups.json") or (isinstance(payload, dict) and "groups" in payload):
        parsed = _from_grpo_groups(payload)
    elif isinstance(payload, list):
        parsed = [_traj_from_row(row) for row in payload]
    else:
        parsed = []
    for traj in parsed:
        if traj is not None:
            yield traj


def load_trajectories(dump_paths: list[Path]) -> list[dict[str, Any]]:
    """One record per (prompt, session). Later files / later jsonl lines win."""
    by_session: dict[tuple[str, int], dict[str, Any]] = {}
    for dump in dump_paths:
        for path in _iter_dump_files(dump):
            print(f"[export_rft] reading {path}", flush=True)
            for traj in _iter_file_trajs(path):
                by_session[traj["session_key"]] = _keep_traj(traj)
    return list(by_session.values())


def reject_reason(traj: dict[str, Any]) -> str | None:
    if float(traj.get("em") or 0.0) < 1.0:
        return "em"
    if not traj.get("structure_ok"):
        return "structure"
    extra = {
        "sandgraph_trajectory": traj.get("trajectory") or [],
        "sandgraph_state_steps": traj.get("state_steps") or [],
    }
    if not trajectory_has_effective_prune(extra):
        return "no_prune"
    steps = list(traj.get("state_steps") or [])
    if count_invalid_parse_steps(steps) > 0:
        return "invalid"
    if not any(_step_messages(step) for step in steps if isinstance(step, dict)):
        return "no_messages"
    return None


def pick_one(trajs: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = sorted(
        trajs,
        key=lambda t: (len(t.get("state_steps") or []), str(t.get("session_key"))),
    )
    return ranked[len(ranked) // 2]


def sft_rows_from_traj(traj: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for step_i, step in enumerate(traj.get("state_steps") or []):
        if not isinstance(step, dict):
            continue
        messages = _step_messages(step)
        if messages is None:
            continue
        rows.append(
            {
                "messages": messages,
                "prompt_uid": traj["prompt_uid"],
                "dataset": traj.get("dataset") or "",
                "question": traj.get("question") or "",
                "policy_step": int(step.get("step") or step_i),
            }
        )
    return rows


def export_rft(
    dump_paths: list[Path],
    out_parquet: Path,
    failed_ids_path: Path | None = None,
    train_parquet: Path | None = None,
    failed_parquet: Path | None = None,
    stats_path: Path | None = None,
) -> dict[str, Any]:
    trajectories = load_trajectories(dump_paths)
    reasons: Counter[str] = Counter()
    accepted_by_uid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for traj in trajectories:
        reason = traj.get("reject")
        if reason is None and "state_steps" in traj:
            reason = reject_reason(traj)
        if reason is not None:
            reasons[str(reason)] += 1
            continue
        reasons["accepted"] += 1
        accepted_by_uid[str(traj["prompt_uid"])].append(traj)

    kept: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    for uid in sorted(accepted_by_uid):
        chosen = pick_one(accepted_by_uid[uid])
        rows = sft_rows_from_traj(chosen)
        if not rows:
            reasons["no_messages"] += 1
            reasons["accepted"] -= 1
            continue
        kept.append(chosen)
        sft_rows.extend(rows)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame(sft_rows).to_parquet(out_parquet, index=False)

    seen_uids = {str(t["prompt_uid"]) for t in trajectories}
    accepted_uids = {str(t["prompt_uid"]) for t in kept}
    failed_uids = sorted(seen_uids - accepted_uids)
    if failed_ids_path is not None:
        failed_ids_path.parent.mkdir(parents=True, exist_ok=True)
        failed_ids_path.write_text("\n".join(failed_uids) + ("\n" if failed_uids else ""), encoding="utf-8")
    if train_parquet is not None and failed_parquet is not None:
        write_failed_subset(train_parquet, failed_parquet, failed_uids)

    stats = {
        "n_trajectories": len(trajectories),
        "n_prompts_seen": len(seen_uids),
        "n_prompts_accepted": len(accepted_uids),
        "n_sft_rows": len(sft_rows),
        "reject": dict(reasons),
        "out_parquet": str(out_parquet),
    }
    if stats_path is not None:
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def write_failed_subset(train_parquet: Path, failed_parquet: Path, failed_uids: list[str]) -> None:
    import pandas as pd

    failed = set(failed_uids)
    frame = pd.read_parquet(train_parquet)
    keep: list[bool] = []
    for i, extra in enumerate(frame["extra_info"].tolist() if "extra_info" in frame.columns else [None] * len(frame)):
        extra = extra if isinstance(extra, dict) else {}
        keys = [f"idx:{extra.get('index', i)}"]
        qid = extra.get("question_id")
        if qid is not None and str(qid).strip():
            keys.append(f"qid:{qid}")
        keep.append(any(key in failed for key in keys))
    subset = frame.loc[keep].reset_index(drop=True)
    failed_parquet.parent.mkdir(parents=True, exist_ok=True)
    subset.to_parquet(failed_parquet, index=False)
    print(f"[export_rft] failed subset {len(subset)}/{len(frame)} → {failed_parquet}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dumps", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--failed-ids", type=Path, default=None)
    parser.add_argument("--train-parquet", type=Path, default=None)
    parser.add_argument("--failed-parquet", type=Path, default=None)
    parser.add_argument("--stats", type=Path, default=None)
    args = parser.parse_args(argv)
    export_rft(
        [p.resolve() for p in args.dumps],
        out_parquet=args.out.resolve(),
        failed_ids_path=args.failed_ids.resolve() if args.failed_ids else None,
        train_parquet=args.train_parquet.resolve() if args.train_parquet else None,
        failed_parquet=args.failed_parquet.resolve() if args.failed_parquet else None,
        stats_path=args.stats.resolve() if args.stats else None,
    )


if __name__ == "__main__":
    main()

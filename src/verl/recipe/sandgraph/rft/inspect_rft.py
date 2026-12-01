#!/usr/bin/env python3
# Copyright (c) SandGraph contributors.
"""Sample compact, readable RFT trajectories from the 31G val dump.

Do not open raw/0.jsonl in rollout_viewer (loads every line). This streams once,
keeps last-win sessions, and writes a small markdown pack::

  conda activate sandgraph
  cd src/verl
  python -m recipe.sandgraph.rft.inspect_rft \\
    --dumps $SANDGRAPH_REPO_ROOT/results/rft/sandgraph-rft-qwen3-1.7b/hotpotqa_musique/n4 \\
    --train-parquet $SANDGRAPH_REPO_ROOT/datasets/graph_r1/hotpotqa_musique/train.parquet \\
    --out $SANDGRAPH_REPO_ROOT/datasets/rft/inspect
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_VERL_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _VERL_ROOT.parents[1]
for _p in (_VERL_ROOT, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from recipe.sandgraph.rft.export_rft_parquet import (  # noqa: E402
    _iter_dump_files,
    _iter_file_trajs,
    reject_reason,
)

_ACTION_RE = re.compile(r"<(expand|prune|verify|answer)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
_REASON_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_GRAPH_N_RE = re.compile(r"# Graph State \((\d+) passages\)")


def _generation(step: dict[str, Any]) -> str:
    assistant = step.get("assistant")
    if isinstance(assistant, dict):
        for key in ("generation", "content"):
            text = assistant.get(key)
            if isinstance(text, str) and text.strip():
                return text
        return ""
    return str(assistant or "")


def _user_text(step: dict[str, Any]) -> str:
    for message in step.get("prompt_messages") or []:
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _compact_step(step: dict[str, Any]) -> dict[str, Any]:
    gen = _generation(step)
    user = _user_text(step)
    tags = [(name.lower(), body.strip()) for name, body in _ACTION_RE.findall(gen)]
    reason = _REASON_RE.search(gen)
    graph_n = _GRAPH_N_RE.search(user)
    assistant = step.get("assistant") if isinstance(step.get("assistant"), dict) else {}
    tools = []
    for row in step.get("tool_results") or []:
        if not isinstance(row, dict):
            continue
        tools.append(
            {
                "tool": str(row.get("tool") or ""),
                "ok": bool(row.get("ok")),
                "passive": bool(row.get("passive")),
            }
        )
    return {
        "step": int(step.get("step") or 0),
        "actions": [{"name": n, "body": b} for n, b in tags],
        "reasoning": (reason.group(1).strip() if reason else ""),
        "generation": gen,
        "graph_n": int(graph_n.group(1)) if graph_n else None,
        "parse_status": assistant.get("parse_status"),
        "valid": assistant.get("is_action_valid"),
        "tools": tools,
    }


def _compact_traj(traj: dict[str, Any], source: str) -> dict[str, Any]:
    reason = reject_reason(traj)
    return {
        "prompt_uid": str(traj.get("prompt_uid") or ""),
        "session_id": int(traj.get("session_key")[1]) if traj.get("session_key") else 0,
        "source": source,
        "question": str(traj.get("question") or ""),
        "gold": traj.get("gold_answer"),
        "pred": str(traj.get("pred_answer") or ""),
        "em": float(traj.get("em") or 0.0),
        "reject": reason or "accepted",
        "n_steps": len(traj.get("state_steps") or []),
        "steps": [_compact_step(s) for s in traj.get("state_steps") or [] if isinstance(s, dict)],
    }


def _load_sources(train_parquet: Path | None) -> dict[str, str]:
    if train_parquet is None or not train_parquet.is_file():
        return {}
    import pandas as pd

    frame = pd.read_parquet(train_parquet)
    out: dict[str, str] = {}
    for i, extra in enumerate(frame["extra_info"].tolist() if "extra_info" in frame.columns else []):
        extra = extra if isinstance(extra, dict) else {}
        ds = str(extra.get("dataset") or frame.iloc[i].get("data_source") or "")
        if "data_source" in frame.columns:
            ds = str(frame.iloc[i]["data_source"] or ds)
        out[f"idx:{extra.get('index', i)}"] = ds
    return out


def load_compact(dump_paths: list[Path], sources: dict[str, str]) -> list[dict[str, Any]]:
    by_session: dict[tuple[str, int], dict[str, Any]] = {}
    for dump in dump_paths:
        for path in _iter_dump_files(dump):
            if path.name == "predictions.json":
                continue
            print(f"[inspect_rft] reading {path}", flush=True)
            for traj in _iter_file_trajs(path):
                uid = str(traj.get("prompt_uid") or "")
                by_session[traj["session_key"]] = _compact_traj(traj, source=sources.get(uid, ""))
    return list(by_session.values())


def _src_key(card: dict[str, Any]) -> str:
    src = str(card.get("source") or "")
    if "musique" in src:
        return "musique"
    if "hotpot" in src:
        return "hotpotqa"
    return src or "unknown"


def sample_cards(
    cards: list[dict[str, Any]],
    per_bucket: int,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for card in cards:
        grouped[str(card.get("reject") or "accepted")].append(card)

    out: dict[str, list[dict[str, Any]]] = {}
    for bucket in ("accepted", "no_prune", "invalid", "em"):
        pool = grouped.get(bucket, [])
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for card in pool:
            by_src[_src_key(card)].append(card)
        picked: list[dict[str, Any]] = []
        sources = ["hotpotqa", "musique"]
        quota = max(1, per_bucket // max(1, len(sources)))
        for src in sources:
            rows = list(by_src.get(src) or [])
            rng.shuffle(rows)
            # mix short vs longer in accepted / no_prune
            rows.sort(key=lambda c: (c.get("n_steps") or 0, c.get("prompt_uid") or ""))
            if len(rows) > quota:
                half = quota // 2
                chosen = rows[:half] + rows[-max(1, quota - half) :]
            else:
                chosen = rows
            picked.extend(chosen[:quota])
        if len(picked) < per_bucket:
            rest = [c for c in pool if c not in picked]
            rng.shuffle(rest)
            picked.extend(rest[: per_bucket - len(picked)])
        # unique by (uid, session)
        seen: set[tuple[str, int]] = set()
        uniq: list[dict[str, Any]] = []
        for card in picked:
            key = (str(card.get("prompt_uid")), int(card.get("session_id") or 0))
            if key in seen:
                continue
            seen.add(key)
            uniq.append(card)
        out[bucket] = uniq[:per_bucket]
    return out


def _gold_text(gold: Any) -> str:
    if isinstance(gold, list):
        return " | ".join(str(x) for x in gold)
    return str(gold or "")


def _md_card(card: dict[str, Any]) -> str:
    lines = [
        f"## {card.get('prompt_uid')}  session={card.get('session_id')}  {_src_key(card)}  "
        f"reject=`{card.get('reject')}`  steps={card.get('n_steps')}  em={card.get('em')}",
        "",
        f"- Q: {card.get('question')}",
        f"- gold: `{_gold_text(card.get('gold'))}`",
        f"- pred: `{card.get('pred')}`",
        "",
    ]
    for step in card.get("steps") or []:
        actions = step.get("actions") or []
        label = ",".join(a.get("name") or "?" for a in actions) or "no-action"
        graph = step.get("graph_n")
        graph_s = f" graph={graph}" if graph is not None else ""
        parse = step.get("parse_status") or ""
        tools = ",".join(f"{t.get('tool')}{'✓' if t.get('ok') else '✗'}" for t in (step.get("tools") or []))
        lines.append(f"### step {step.get('step')} `{label}`{graph_s}  parse={parse}  tools={tools}")
        reason = str(step.get("reasoning") or "").strip()
        if reason:
            lines.append("")
            lines.append(reason)
            lines.append("")
        elif str(step.get("generation") or "").strip():
            lines.append("")
            lines.append("```")
            lines.append(str(step.get("generation")).strip())
            lines.append("```")
            lines.append("")
        for action in actions:
            body = str(action.get("body") or "").replace("\n", " ").strip()
            lines.append(f"- `<{action.get('name')}>` {body}")
        lines.append("")
    return "\n".join(lines)


def write_pack(
    sampled: dict[str, list[dict[str, Any]]],
    cards: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = defaultdict(int)
    src_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for card in cards:
        bucket = str(card.get("reject") or "accepted")
        counts[bucket] += 1
        src_counts[bucket][_src_key(card)] += 1

    index = [
        "# RFT inspect",
        "",
        "Compact samples from the n=4 dump. Full dump is 31G; do not open it in rollout_viewer.",
        "",
        "## dump counts",
        "",
        "| bucket | n | hotpot | musique |",
        "|---|---:|---:|---:|",
    ]
    for bucket in ("accepted", "no_prune", "invalid", "em", "structure", "no_messages"):
        if bucket not in counts:
            continue
        index.append(f"| {bucket} | {counts[bucket]} | {src_counts[bucket].get('hotpotqa', 0)} | {src_counts[bucket].get('musique', 0)} |")
    index.extend(["", "## files", ""])
    (out_dir / "samples.json").write_text(
        json.dumps(sampled, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for bucket, rows in sampled.items():
        path = out_dir / f"{bucket}.md"
        parts = [f"# {bucket}  (n={len(rows)} sampled)", ""]
        parts.extend(_md_card(c) for c in rows)
        path.write_text("\n".join(parts).rstrip() + "\n", encoding="utf-8")
        index.append(f"- [{bucket}.md]({bucket}.md)  sampled {len(rows)}")
    (out_dir / "index.md").write_text("\n".join(index).rstrip() + "\n", encoding="utf-8")
    print(f"[inspect_rft] wrote {out_dir}", flush=True)
    print(json.dumps({"dump_counts": dict(counts), "sampled": {k: len(v) for k, v in sampled.items()}}, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dumps", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-parquet", type=Path, default=None)
    parser.add_argument("--per-bucket", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    sources = _load_sources(args.train_parquet.resolve() if args.train_parquet else None)
    cards = load_compact([p.resolve() for p in args.dumps], sources=sources)
    sampled = sample_cards(cards, per_bucket=args.per_bucket, seed=args.seed)
    write_pack(sampled, cards, args.out.resolve())


if __name__ == "__main__":
    main()

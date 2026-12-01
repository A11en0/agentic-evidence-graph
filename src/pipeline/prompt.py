"""SandGraph prompt templates + message assembly + action/verify parse.

Policy turn parse (first action tag) is inlined in ``agent_loop_manager``.
Graph State / Action History rendering lives on ``LocalGraphEnv``.

Helpers here:
  1. ``render_graph_state_text`` / ``assemble_policy_observation`` / action-trace formatting.
  2. ``postprocess_response`` — decode → stop-tag truncate → re-encode.
  3. ``parse_action_payload`` / ``ACTION_BODY_RE`` / ``THINK_BODY_RE``.
  4. Verify prompt + ``parse_verify_generation``.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Policy prompt
# ---------------------------------------------------------------------------

PROTOCOL_ID = "sandgraph_tag_v33_sio"


def normalize_question(question: str) -> str:
    q = question.strip()
    if q and q[-1] != "?":
        q += "?"
    return q


_THINK_TAG = "reasoning"
THINK_OPEN = f"<{_THINK_TAG}>"
THINK_CLOSE = f"</{_THINK_TAG}>"

TAG_AGENT_ROLE_LINE = f"""
You are an expert agent tasked with answering the given question step-by-step over a passage graph.
The graph starts empty: retrieve passages with expand before you can prune or answer from evidence.
Graph State is your working set. ## Passages hold full text. ## Anchor Passages and Entities lists high-relevance bridge passages and their linked entities (use these to plan the next hop). ## Prune Candidates suggests low-relevance distractors, but any `p_n` in ## Passages may also be pruned.
Action History lists prior tool calls with <result>.
""".strip()

# After each search, you need to summarize and refine the existing documents in <refine> and </refine>.

TAG_AGENT_STEP_INSTRUCTION = f"""
Now it's your turn to respond for the current step.
You should first summarize and refine the existing passages in graph within {THINK_OPEN} {THINK_CLOSE} tags.
After completing your reasoning, choose only one of the following actions, in this order:
1. If the graph is empty or you still lack facts, put a concrete search question between <expand> and </expand>.
2. If any passages are unrelated to the question, prune those ids this turn, for example <prune> p_i, p_j </prune>.
3. If the graph already has evidence but you are unsure whether it is enough to answer, empty <verify></verify> only.
4. If the graph already supports a unique answer, output only the concise target entity, name, or numeric value within <answer> and </answer> tags that strictly matches the entity type requested by the question (e.g., if asked "Which film...", output the film title, not the year; if asked "Which city...", output the city, not the country), without detailed illustrations or extraneous modifiers. For example, <answer> Beijing </answer> (NOT <answer> Beijing, China </answer> or <answer> Beijing city </answer>).
""".strip()

TAG_AGENT_TURN_ANCHOR_NO_HISTORY = f"Graph is empty: first reason within {THINK_OPEN}...{THINK_CLOSE}, then expand with a concrete search question."
TAG_AGENT_TURN_ANCHOR_FINAL_TURN = (
    f"FINAL TURN REACHED (no further expand, prune, or verify is allowed): "
    f"first reason within {THINK_OPEN}...{THINK_CLOSE}, then you MUST immediately output "
    "your best concise final answer entity within <answer> and </answer> tags (for example, <answer> Beijing </answer>)."
)
TAG_AGENT_TURN_ANCHOR_AFTER_EXPAND = (
    f"Given the last expand <result>, first reason within {THINK_OPEN}...{THINK_CLOSE}, "
    "then verify or answer if evidence is enough. For example, <answer> Beijing </answer>. "
    "Otherwise expand with a new search question (do not repeat the same query)."
)
TAG_AGENT_TURN_ANCHOR_AFTER_EXPAND_EARLY_STOP = (
    f"Given the last expand <result>, first reason within {THINK_OPEN}...{THINK_CLOSE}. "
    "CRITICAL: If the retrieved passages or existing graph contain sufficient evidence to answer the question, "
    "you are STRICTLY FORBIDDEN from expanding further. You MUST answer directly via concise entity <answer> Beijing </answer>. "
    "Only expand if essential facts are strictly missing."
)
TAG_AGENT_TURN_ANCHOR_AFTER_PRUNE = (
    f"Given the last prune <result>, first reason within {THINK_OPEN}...{THINK_CLOSE}, "
    "then expand if you still lack facts. Otherwise answer with concise entity, e.g. <answer> Beijing </answer>."
)
TAG_AGENT_TURN_ANCHOR_AFTER_VERIFY_SUFFICIENT = (
    f"Verify found the evidence sufficient: first reason within {THINK_OPEN}...{THINK_CLOSE}, "
    "then output only the concise final answer entity, for example <answer> Beijing </answer>."
)
TAG_AGENT_TURN_ANCHOR_AFTER_VERIFY_INSUFFICIENT = (
    f"Verify found the evidence insufficient: first reason within {THINK_OPEN}...{THINK_CLOSE}, "
    "then expand for the missing fact "
    "(prune clear distractors first if they block the next hop)."
)
# Fallback when the last tool is unknown / answer / invalid-only history.
TAG_AGENT_TURN_ANCHOR = (
    f"Given the last <result>, first reason within {THINK_OPEN}...{THINK_CLOSE}, then "
    "take exactly one action. Expand if you still lack facts. "
    "Prune only clear distractors. Otherwise answer with concise entity, e.g. <answer> Beijing </answer>."
)


def select_turn_anchor(
    last_tool: str | None = None,
    verify_status: str | None = None,
    *,
    final_turn: bool = False,
) -> str:
    """Pick a one-line turn anchor from the previous tool."""
    if final_turn:
        return TAG_AGENT_TURN_ANCHOR_FINAL_TURN
    early_stop = os.getenv("SANDGRAPH_EARLY_STOP_PROMPT", "0").lower() in ("1", "true", "yes")
    if not last_tool:
        return TAG_AGENT_TURN_ANCHOR_NO_HISTORY
    if last_tool == "expand":
        return TAG_AGENT_TURN_ANCHOR_AFTER_EXPAND_EARLY_STOP if early_stop else TAG_AGENT_TURN_ANCHOR_AFTER_EXPAND
    if last_tool == "prune":
        return TAG_AGENT_TURN_ANCHOR_AFTER_PRUNE
    if last_tool == "verify":
        if verify_status == "sufficient":
            return TAG_AGENT_TURN_ANCHOR_AFTER_VERIFY_SUFFICIENT
        return TAG_AGENT_TURN_ANCHOR_AFTER_VERIFY_INSUFFICIENT
    return TAG_AGENT_TURN_ANCHOR


def format_last_tool(
    history: list[dict[str, Any]] | None,
) -> tuple[str | None, str | None]:
    """Most recent non-invalid, non-passive tool and verify status (if that tool was verify)."""
    skip_passive = os.getenv("SANDGRAPH_SHOW_PASSIVE_PRUNE", "0").lower() not in ("1", "true", "yes")
    for entry in reversed(history or []):
        if skip_passive and entry.get("passive"):
            continue
        tool = entry["tool"]
        if tool == "invalid":
            continue
        if tool == "verify":
            status = str(entry["result"]["status"]).strip().lower()
            return tool, status if status in ("sufficient", "insufficient") else None
        return tool, None
    return None, None


def extract_reasoning_note(raw_response_or_think: str, max_chars: int = 160) -> str:
    """Keep the last two reasoning sentences, bounded for compact action history."""
    if max_chars <= 0:
        return ""
    text = str(raw_response_or_think or "")
    blocks = list(re.finditer(r"<(reasoning|think)>(.*?)</\1>", text, re.I | re.S))
    if blocks:
        text = blocks[-1].group(2)
    elif "<" in text:
        return ""
    text = " ".join(text.split())
    sentences = [sentence.strip() for sentence in
                 re.split(r"(?<=[.!?。！？])\s+|(?<=[。！？])", text) if sentence.strip()]
    note = " ".join(sentences[-2:])
    # Prefer the most recent conclusion / unresolved slot when the note is long.
    return note[-max_chars:].strip()


def format_action_trace(
    history: list[dict[str, Any]] | None,
    *,
    skip_invalid: bool = False,
    skip_passive: bool = True,
) -> tuple[str, int]:
    """Action History from pre-rendered ``action`` + ``result.observation``."""
    if os.getenv("SANDGRAPH_SHOW_PASSIVE_PRUNE", "0").lower() in ("1", "true", "yes"):
        skip_passive = False
    calls = list(history or [])
    if skip_passive:
        calls = [e for e in calls if not e.get("passive")]
    if skip_invalid:
        calls = [e for e in calls if e["tool"] != "invalid"]
    if not calls:
        return "", 0
    lines = [
        f"Step {i}: "
        + (f"[Note: {call['reasoning_note']}] " if call.get("reasoning_note") else "")
        + f"{call['action']} <result> {str(call['result']['observation']).strip()} </result>"
        for i, call in enumerate(calls, start=1)
    ]
    return "\n".join(lines), len(calls)


def build_agent_messages(
    question: str,
    action_trace: str,
    graph_state: str,
    *,
    step_count: int | None = None,
    last_tool: str | None = None,
    verify_status: str | None = None,
    enable_combined_prune_expand: bool = False,
    final_turn: bool = False,
) -> list[dict[str, Any]]:
    """Single user turn: role+instruction → question → graph → history → turn anchor."""
    memory = action_trace.strip()
    graph = graph_state.strip()
    if final_turn:
        anchor = TAG_AGENT_TURN_ANCHOR_FINAL_TURN
    elif not memory:
        anchor = TAG_AGENT_TURN_ANCHOR_NO_HISTORY
    else:
        anchor = select_turn_anchor(last_tool=last_tool, verify_status=verify_status, final_turn=final_turn)

    instruction = TAG_AGENT_STEP_INSTRUCTION
    if enable_combined_prune_expand:
        if os.getenv("SANDGRAPH_SHOW_PASSIVE_PRUNE", "0").lower() in ("1", "true", "yes"):
            instruction += (
                '\nTo remove distractors and search in one step, use '
                '<prune> p_i, p_j </prune><expand> next hop query </expand>, '
                'or <expand prune="p_i, p_j"> next hop query </expand>. '
                'This pair counts as one action. In reasoning, state resolved facts and the remaining question.'
            )
        else:
            instruction += (
                '\nTo remove distractors and search in one step, use '
                '<expand prune="p_i, p_j"> next hop query </expand>. '
                'This pair counts as one action. In reasoning, state resolved facts and the remaining question.'
            )
    role_line = TAG_AGENT_ROLE_LINE
    if os.getenv("SANDGRAPH_EARLY_STOP_PROMPT", "0").lower() in ("1", "true", "yes"):
        role_line = (
            "CRITICAL CONSTRAINT: Early termination is mandatory. When the graph contains sufficient information to answer the question, you MUST immediately output <answer> text </answer> and are STRICTLY FORBIDDEN from calling <expand>.\n"
            + role_line
        )
    parts: list[str] = [
        role_line,
        instruction,
        f"Your question: {normalize_question(question)}",
    ]
    if graph:
        parts.extend(["", "Your current graph observation is:", graph])
    if memory:
        n_steps = int(step_count) if step_count is not None else max(1, memory.count("Step "))
        parts.extend(["", f"# Action History ({n_steps} steps)", memory])
    parts.extend(["", anchor])
    return [{"role": "user", "content": "\n".join(parts).strip()}]


def render_graph_state_text(
    passages: list[dict[str, Any]],
    *,
    expand_anchors: list[dict[str, Any]],
    all_anchor_entities: list[dict[str, Any]],
    prune_rows: list[dict[str, Any]],
    include_prune_candidates: bool,
    anchor_cap: int,
) -> str:
    """Format ranked passages / anchors / prune rows into ``# Graph State`` text."""
    lines: list[str] = [f"# Graph State ({len(passages)} passages)", "", "## Passages"]
    if not passages:
        lines.append("(none)")
    else:
        for rank, row in enumerate(passages, start=1):
            if rank > 1:
                lines.append("")
            title, _, rest = row["passage"].partition("\n")
            title = title.strip() or "(untitled)"
            body = rest.lstrip("\n").strip()
            header = f"`{row['passage_id']}` (Title: {title})"
            lines.append(f"{header} {body}" if body else header)

    lines.extend(["", "## Anchor Passages and Entities"])
    if not expand_anchors:
        lines.append("(none)")
    else:
        for rank, row in enumerate(expand_anchors, start=1):
            passage_id = row["passage_id"]
            lines.append(f"{rank}. `{passage_id}`")
            linked = [
                ent
                for ent in all_anchor_entities
                if passage_id in ent["linked_passage_ids"]
            ][:anchor_cap]
            for i, ent in enumerate(linked, start=1):
                entity = str(ent["entity"]).replace("`", "'")
                lines.append(f"  {i}. {entity}")

    if include_prune_candidates:
        lines.extend(["", "## Prune Candidates"])
        if not prune_rows:
            lines.append("(none)")
        else:
            for rank, row in enumerate(prune_rows, start=1):
                lines.append(f"{rank}. `{row['passage_id']}`")

    return "\n".join(lines).strip() + "\n"


def assemble_policy_observation(
    question: str,
    graph_state: str,
    passages: list[dict[str, Any]],
    ppr_anchor_content_ids: list[str],
    history: list[dict[str, Any]] | None,
    *,
    enable_combined_prune_expand: bool = False,
    final_turn: bool = False,
) -> dict[str, Any]:
    """Build policy observation dict from question + graph text + tool history."""
    action_trace, step_count = format_action_trace(history)
    last_tool, verify_status = format_last_tool(history)
    messages = build_agent_messages(
        question,
        action_trace=action_trace,
        graph_state=graph_state,
        step_count=step_count or None,
        last_tool=last_tool,
        verify_status=verify_status,
        enable_combined_prune_expand=enable_combined_prune_expand,
        final_turn=final_turn,
    )
    obs_parts = [graph_state.strip()]
    if action_trace.strip():
        obs_parts.append(action_trace.strip())
    return {
        "prompt_messages": messages,
        "state_observation": "\n\n".join(obs_parts).strip() + "\n",
        "ppr_anchor_content_ids": list(ppr_anchor_content_ids),
        "passages": passages,
    }


# ---------------------------------------------------------------------------
# Action parse + tool argument helpers
# ---------------------------------------------------------------------------

ACTION_TAGS = ("expand", "prune", "verify", "answer")
STOP_SEQUENCES = ["</prune>", "</expand>", "</verify>", "</answer>"]

INVALID_ACTION_ERROR = (
    f"invalid action: after {THINK_OPEN}...{THINK_CLOSE}, "
    "put a concrete search question between <expand> and </expand>, "
    "or <prune> p_i, p_j </prune> with any `p_n` ids from ## Passages, "
    "empty <verify></verify> only, "
    "or <answer> text </answer>"
)

# Search-R1: first <tag>...</tag> wins (one action per turn).
ACTION_BODY_RE = re.compile(
    r"<(expand|prune|verify|answer)>(.*?)</\1>",
    re.DOTALL | re.IGNORECASE,
)
THINK_BODY_RE = re.compile(
    rf"{re.escape(THINK_OPEN)}(.*?){re.escape(THINK_CLOSE)}",
    re.DOTALL | re.IGNORECASE,
)
_PASSAGE_ID_RE = re.compile(r"p_\d+", re.IGNORECASE)


@dataclass
class ParsedAction:
    name: str
    arguments: dict[str, Any]


def parse_prune_passage_ids(raw: Any) -> list[str]:
    """Parse prune ids from list or ``p_1, p_2`` / ``p_1 p_2`` text."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = str(raw).strip()
    if not text:
        return []
    found = _PASSAGE_ID_RE.findall(text)
    if found:
        return [f"p_{int(m.split('_', 1)[1])}" for m in found]
    parts = re.split(r"[,;\s]+", text)
    return [p for p in (str(x).strip() for x in parts) if p]


def parse_action_payload(action: str, payload: str) -> ParsedAction | None:
    action_name = str(action or "").strip().lower()
    body = (payload or "").strip()
    if body.endswith("..."):
        body = body[:-3].rstrip()

    if action_name == "answer":
        if not body:
            return None
        if body.startswith("{"):
            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                return None
            if not isinstance(data, dict):
                return None
            final_answer = data.get("final_answer", data.get("answer", ""))
            if not str(final_answer).strip():
                return None
            return ParsedAction(
                name="answer",
                arguments={"final_answer": str(final_answer).strip()},
            )
        return ParsedAction(name="answer", arguments={"final_answer": body})

    if action_name == "expand":
        query = body
        if body.startswith("{"):
            try:
                data, _ = json.JSONDecoder().raw_decode(body)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict):
                query = str(data.get("query") or "").strip() or body
        query = " ".join(str(query or "").strip().split())
        if not query:
            return None
        return ParsedAction(name="expand", arguments={"query": query})

    if action_name == "prune":
        ids = parse_prune_passage_ids(body)
        if body.startswith("{") and not ids:
            try:
                data, _ = json.JSONDecoder().raw_decode(body)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict):
                ids = parse_prune_passage_ids(data.get("passage_ids"))
        if not ids:
            return None
        return ParsedAction(name="prune", arguments={"passage_ids": ids})

    if action_name == "verify":
        if body:
            return None
        return ParsedAction(name="verify", arguments={})

    return None


_TRAILING_ACTION_AFTER_UNCLOSED_THOUGHT_RE = re.compile(
    r"\s*<(?:reasoning|think)>.*?"
    r"(?=(?:<prune>[^<>]*</prune>\s*)?"
    r"<(?:expand|prune|verify|answer)(?:\s+prune\s*=\s*[\"'][^\"']*[\"'])?\s*>"
    r"[^<>]*(?:</(?:expand|prune|verify|answer)>\s*)?$)",
    re.I | re.S,
)


def _action_search_offset(text: str) -> int:
    """Skip contiguous leading closed reasoning/think blocks, or an unclosed block before a trailing action tag."""
    offset = 0
    while True:
        match = re.match(r"\s*<(reasoning|think)>.*?</\1>", text[offset:], re.I | re.S)
        if match is None:
            unclosed = _TRAILING_ACTION_AFTER_UNCLOSED_THOUGHT_RE.match(text[offset:])
            if unclosed is not None:
                offset += unclosed.end()
            return offset
        offset += match.end()


def action_search_text(text: str) -> str:
    """Expose actions outside leading thoughts; an unclosed thought has no action."""
    suffix = text[_action_search_offset(text):]
    if re.match(r"\s*<(?:reasoning|think)>", suffix, re.I):
        return ""
    return suffix


def _combined_prune_expand_match(text: str) -> re.Match | None:
    # Only combine the first tool action after any reasoning block; unrelated actions keep v1 first-action semantics.
    offset = _action_search_offset(text)
    if not action_search_text(text):
        return None
    first = re.search(r"<(?:expand|prune|verify|answer)\b", text[offset:], re.I)
    if first is None:
        return None
    pattern = (
        r"(?:<prune>(?P<ids>[^<>]*?)</prune>\s*<expand>"
        r"|<expand\s+prune\s*=\s*[\"'](?P<attr_ids>.*?)[\"']\s*>)"
        r"(?P<query>.*?)</expand>"
    )
    return re.compile(pattern, re.I | re.S).match(text, offset + first.start())


def parse_combined_prune_and_expand(text: str) -> tuple[list[str], str] | None:
    """Parse adjacent prune→expand tags or an expand's quoted prune attribute."""
    match = _combined_prune_expand_match(text)
    if match is None:
        return None
    ids = parse_prune_passage_ids(match.group("ids") or match.group("attr_ids"))
    action = parse_action_payload("expand", match.group("query"))
    if not ids or action is None:
        return None
    return ids, action.arguments["query"]


def postprocess_response(
    tokenizer: Any,
    token_ids: list[int],
    max_length: int | None = None,
    *,
    enable_combined_prune_expand: bool = False,
) -> tuple[list[int], str, str]:
    """Decode → stop-tag truncate → re-encode (Search-R1 ``_postprocess_responses``).

    With combined actions enabled, keep adjacent prune→expand through its close.
    Otherwise cut at earliest ``</tag>`` after the leading closed thought blocks; if stop
    omitted the close, append it for the first open tag. Returns ``(new_ids, raw_text, segment_text)``.
    """
    raw_text = tokenizer.decode(token_ids, skip_special_tokens=True)
    text = raw_text or ""
    offset = _action_search_offset(text)
    if not action_search_text(text):
        offset = len(text)
    # Some backends omit the expand stop string, including after a completed prune.
    if enable_combined_prune_expand and "</expand>" not in text[offset:].lower():
        candidate = text.rstrip() + "</expand>"
        if parse_combined_prune_and_expand(candidate) is not None:
            text = candidate
    lower = text.lower()
    closes = [(lower.find(f"</{t}>", offset), t) for t in ACTION_TAGS]
    closes = [(i, t) for i, t in closes if i >= 0]
    combined = _combined_prune_expand_match(text) if enable_combined_prune_expand else None
    if combined is not None and parse_combined_prune_and_expand(text) is not None:
        segment_text = text[:combined.end()]
    elif closes:
        i, t = min(closes)
        segment_text = text[:i] + f"</{t}>"
    else:
        opens = [(lower.find(f"<{t}>", offset), t) for t in ACTION_TAGS]
        opens = [(i, t) for i, t in opens if i >= 0]
        if opens:
            _, t = min(opens)
            segment_text = text.rstrip() + f"</{t}>"
        else:
            segment_text = text
    if not segment_text:
        return [], raw_text, segment_text
    encoded = tokenizer.encode(segment_text, add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    new_ids = [int(x) for x in list(encoded)]
    if max_length is not None and len(new_ids) > int(max_length):
        new_ids = new_ids[: int(max_length)]
        segment_text = tokenizer.decode(new_ids, skip_special_tokens=True)
    return new_ids, raw_text, segment_text


# ---------------------------------------------------------------------------
# Verify prompt + parse
# ---------------------------------------------------------------------------

VERIFY_PROMPT = """
You are a read-only evidence judge for a multi-hop QA agent over a passage graph.
You do not expand, prune, or give the agent's final answer. You only decide whether
the current ## Passages already suffice to answer the question.

Read ## Passages as the evidence set. Use ## Anchor Passages and Entities as bridge
hints for multi-hop links.
Action History lists prior tool calls with <result>.

Judge sufficiency:
- sufficient: the active passages close the multi-hop chain and support one unique
  answer without guessing or inventing facts absent from the graph.
- insufficient: a required hop, entity link, or fact is missing, passages conflict,
  or answering would require guessing. State what is missing. Do not suggest repeating
  an expand query already present in History.

Reason briefly, then output exactly one block:
<result>
status: sufficient|insufficient
reason: one short line
</result>
""".strip()

_VERIFY_RESULT_RE = re.compile(r"<result>(.*?)</result>", re.DOTALL | re.IGNORECASE)
_VERIFY_STATUS_RE = re.compile(
    r"^\s*status\s*:\s*(sufficient|insufficient)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_VERIFY_REASON_RE = re.compile(
    r"^\s*reason\s*:\s*(.*)$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


def build_verify_prompt(
    question: str,
    graph_state: str,
    action_trace: str = "",
    step_count: int | None = None,
) -> str:
    """SIO order: instruction → question → graph → history."""
    parts = [VERIFY_PROMPT, "", f"Your question: {normalize_question(question)}"]
    graph = str(graph_state or "").strip()
    if graph:
        parts.extend(["", "Your current graph observation is:", graph])
    memory = str(action_trace or "").strip()
    if memory:
        n_steps = int(step_count) if step_count is not None else max(1, memory.count("Step "))
        parts.extend(["", f"# Action History ({n_steps} steps)", memory])
    parts.extend(["", "Output exactly one <result> with status and a short reason."])
    return "\n".join(parts).strip()


def parse_verify_generation(text: str) -> dict[str, Any]:
    """Extract ``status`` / ``reason`` from ``<result>``.

    Length is bounded by verify ``max_response_length`` on the full generation;
    reason is taken as written (no secondary char cap).
    """
    raw = str(text or "")
    if "<result>" in raw.lower() and "</result>" not in raw.lower():
        raw = raw.rstrip() + "\n</result>"

    match = _VERIFY_RESULT_RE.search(raw)
    if not match:
        return {
            "ok": False,
            "status": "insufficient",
            "reason": "verify output missing <result> block",
        }
    body = match.group(1).strip()
    status_m = _VERIFY_STATUS_RE.search(body)
    if not status_m:
        return {
            "ok": False,
            "status": "insufficient",
            "reason": "verify result missing status: sufficient|insufficient",
        }
    reason_m = _VERIFY_REASON_RE.search(body)
    return {
        "ok": True,
        "status": status_m.group(1).strip().lower(),
        "reason": reason_m.group(1).strip() if reason_m else "",
    }

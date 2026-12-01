"""Tests for SandGraph tag protocol (expand / prune / answer)."""

from __future__ import annotations

import pytest

from src.pipeline.prompt import (
    ACTION_BODY_RE,
    THINK_BODY_RE,
    _action_search_offset,
    action_search_text,
    parse_combined_prune_and_expand,
    parse_action_payload,
    postprocess_response,
)


class _FakeTokenizer:
    def __init__(self) -> None:
        self.vocab = {"<|pad|>": 0}
        self._next_id = 1

    def _id_for(self, piece: str) -> int:
        if piece not in self.vocab:
            self.vocab[piece] = self._next_id
            self._next_id += 1
        return self.vocab[piece]

    def decode(self, token_ids, skip_special_tokens=False):
        del skip_special_tokens
        rev = {v: k for k, v in self.vocab.items()}
        return "".join(rev.get(int(i), "?") for i in token_ids)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        if not text:
            return []
        return [self._id_for(ch) for ch in text]


def _segment(raw: str) -> str:
    """Run the same decode→truncate→re-encode path as training."""
    tok = _FakeTokenizer()
    _, _, segment_text = postprocess_response(tok, tok.encode(raw))
    return segment_text


def _parse_actions(segment: str) -> list:
    """Mirror agent_loop_manager inline parse (first action tag only)."""
    action_m = ACTION_BODY_RE.search(action_search_text(segment))
    if action_m is None:
        return []
    action = parse_action_payload(action_m.group(1).lower(), action_m.group(2))
    return [action] if action is not None else []


def test_postprocess_truncates_junk_after_expand_close():
    raw = "<think>trace hop</think>\n<expand> next hop query </expand> extra junk"
    segment = _segment(raw)
    assert segment.endswith("</expand>")
    assert "extra junk" not in segment


def test_postprocess_truncates_at_earliest_tool_close():
    raw = "<expand> q </expand> then <answer> a </answer>"
    segment = _segment(raw)
    assert segment == "<expand> q </expand>"


def test_stray_gt_before_close_not_repaired():
    raw = '<think>trace hop</think>\n<expand>{"query": "medals"}></expand>'
    actions = _parse_actions(_segment(raw))
    # Truncate-only postprocess does not strip the stray ``>``; payload parser still accepts it.
    assert len(actions) == 1
    assert actions[0].arguments["query"] == "medals"


def test_missing_close_tag_stop_closed():
    raw = '<think>hop</think>\n<expand>{"query": "medals"}'
    segment = _segment(raw)
    assert segment.endswith("</expand>")
    actions = _parse_actions(segment)
    assert len(actions) == 1
    assert actions[0].arguments["query"] == "medals"
    assert actions[0].name == "expand"


def test_stop_omitted_answer_close_tag():
    raw = "<think>done</think>\n<answer>Pulitzer Prize"
    segment = _segment(raw)
    assert segment.endswith("</answer>")
    actions = _parse_actions(segment)
    assert len(actions) == 1
    assert actions[0].name == "answer"


def test_parse_direct_expand_without_think():
    raw = "<expand> plain text query </expand>"
    actions = _parse_actions(_segment(raw))
    assert len(actions) == 1
    assert actions[0].name == "expand"
    assert actions[0].arguments["query"] == "plain text query"


def test_parse_plain_expand_bootstrap():
    raw = "<think>empty graph</think>\n<expand> Frank Lamson-Scribner adoption location </expand>"
    actions = _parse_actions(_segment(raw))
    assert len(actions) == 1
    assert actions[0].name == "expand"
    assert actions[0].arguments == {
        "query": "Frank Lamson-Scribner adoption location",
    }


def test_parse_json_expand_query():
    raw = '<expand>{"query": "Vancouver Canucks 1986"}</expand>'
    actions = _parse_actions(_segment(raw))
    assert len(actions) == 1
    assert actions[0].name == "expand"
    assert actions[0].arguments["query"] == "Vancouver Canucks 1986"


def test_reject_empty_expand():
    raw = "<expand>   </expand>"
    actions = _parse_actions(_segment(raw))
    assert actions == []


def test_paren_open_expand_tag_not_repaired():
    raw = "<reasoning>need info</reasoning>\n(expand> 2008 Is Google Making Us Stupid article finalists </expand>"
    segment = _segment(raw)
    assert THINK_BODY_RE.search(segment) is not None
    assert _parse_actions(segment) == []


def test_prune_then_expand_keeps_first_action_only():
    raw = "<think>drop distractors then hop</think>\n<prune>p_4, p_5</prune>\n<expand> next hop </expand>"
    # postprocess truncates at first close; first-action rule keeps prune only.
    segment = _segment(raw)
    assert "</expand>" not in segment
    actions = _parse_actions(segment)
    assert [a.name for a in actions] == ["prune"]


@pytest.mark.parametrize("prefix", [
    "<reasoning>first</reasoning><think>ignore <prune>p_1</prune></think>",
    " \n<THINK>ignore <expand>old</expand></THINK>\n<reasoning>done</reasoning> ",
    "<reasoning>first</reasoning><reasoning>ignore <verify></verify></reasoning>",
])
def test_contiguous_leading_thoughts_share_action_boundary(prefix):
    assert _action_search_offset(prefix + "<answer>Paris</answer>") == len(prefix.rstrip())
    segment = _segment(prefix + "<answer>Paris</answer>junk")
    assert segment == prefix + "<answer>Paris</answer>"
    assert _parse_actions(segment)[0].name == "answer"
    assert parse_combined_prune_and_expand(segment) is None


def test_later_reasoning_cannot_move_boundary_past_first_action():
    raw = ("<reasoning>first</reasoning><prune>p_1</prune>"
           "<reasoning>later</reasoning><expand>next</expand>")
    assert _segment(raw) == "<reasoning>first</reasoning><prune>p_1</prune>"
    assert _parse_actions(_segment(raw))[0].name == "prune"
    assert parse_combined_prune_and_expand(raw) is None


def test_combined_action_uses_same_boundary_after_mixed_thoughts():
    prefix = "<reasoning>first</reasoning><think>avoid <prune>p_9</prune><expand>old</expand></think>"
    raw = prefix + "<prune>p_1</prune><expand>new hop</expand>junk"
    tok = _FakeTokenizer()
    _, _, segment = postprocess_response(tok, tok.encode(raw), enable_combined_prune_expand=True)
    assert segment == raw.removesuffix("junk")
    assert parse_combined_prune_and_expand(segment) == (["p_1"], "new hop")


@pytest.mark.parametrize("prefix", ["", "<think>closed</think>"])
@pytest.mark.parametrize("tag", ["reasoning", "think"])
def test_unclosed_thought_never_executes_embedded_actions(prefix, tag):
    raw = prefix + f"<{tag}>example <prune>p_1</prune><expand>old</expand>"
    assert _segment(raw) == raw
    assert _parse_actions(raw) == []
    assert parse_combined_prune_and_expand(raw) is None

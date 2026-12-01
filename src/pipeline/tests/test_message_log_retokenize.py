"""Tests for stop-tag postprocess + re-tokenize alignment."""

from __future__ import annotations

from src.pipeline.prompt import (
    THINK_CLOSE,
    THINK_OPEN,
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


def test_retokenize_truncates_junk_after_closing_tag():
    tok = _FakeTokenizer()
    segment = f"{THINK_OPEN}hop{THINK_CLOSE}\n<expand> next hop query </expand>"
    raw_ids = tok.encode(segment + "extra junk after action")
    new_ids, raw_text, segment_text = postprocess_response(tok, raw_ids)
    assert "extra junk" in raw_text
    assert "extra junk" not in segment_text
    assert segment_text.endswith("</expand>")
    assert tok.decode(new_ids) == segment_text


def test_retokenize_stop_closes_open_search_tag():
    tok = _FakeTokenizer()
    partial = f"{THINK_OPEN}plan{THINK_CLOSE}\n<expand> next hop"
    raw_ids = tok.encode(partial)
    new_ids, _, segment_text = postprocess_response(tok, raw_ids)
    assert segment_text.endswith("</expand>")
    assert tok.decode(new_ids) == segment_text

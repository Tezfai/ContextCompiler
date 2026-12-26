"""Unit tests for TokenCounter and deterministic offline fallback behavior."""

from __future__ import annotations

import pytest
import tiktoken

from context_compiler.domain import TokenSource
from context_compiler.tokenization import TokenCounter


def test_token_counter_basic_counts_and_truncation() -> None:
    counter = TokenCounter()
    assert counter.count_tokens("") == 0
    assert counter.count_messages([]) == 0

    text = "ContextCompiler compiles minimal prompt contexts with chunk provenance."
    count = counter.count_tokens(text)
    assert count > 0
    assert counter.count_tokens(text) == count

    msg_count = counter.count_messages(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": text},
        ]
    )
    assert msg_count > count

    truncated = counter.truncate_to_tokens(text, 5)
    assert counter.count_tokens(truncated) <= 5
    assert counter.truncate_to_tokens(text, 0) == ""
    assert counter.truncate_to_tokens(text, count + 10) == text

    with pytest.raises(ValueError, match="max_tokens"):
        counter.truncate_to_tokens(text, -1)


def test_token_counter_explicit_fallback_when_tiktoken_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_encoding(_name: str) -> tiktoken.Encoding:
        raise RuntimeError("offline environment without cached BPE file")

    monkeypatch.setattr(tiktoken, "get_encoding", _fail_encoding)

    counter = TokenCounter(allow_fallback=True)
    assert counter.token_source == TokenSource.DETERMINISTIC_FALLBACK
    assert counter.tokenizer_name == "deterministic_regex_v1"

    sample = "Clause 4.2: Renewal requires 60 days written notice."
    count = counter.count_tokens(sample)
    assert count >= 8
    truncated = counter.truncate_to_tokens(sample, 4)
    assert counter.count_tokens(truncated) == 4

    with pytest.raises(RuntimeError, match="offline environment"):
        TokenCounter(allow_fallback=False)

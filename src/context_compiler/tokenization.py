"""Deterministic token counting via tiktoken with an explicit offline fallback."""

from __future__ import annotations

import re
from collections.abc import Sequence

import tiktoken

from context_compiler.domain.models import TokenSource

_FALLBACK_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class TokenCounter:
    """Count and bound tokens cleanly while declaring the active tokenizer source."""

    def __init__(
        self,
        encoding_name: str = "cl100k_base",
        *,
        allow_fallback: bool = True,
    ) -> None:
        self._encoding_name = encoding_name
        self._encoding: tiktoken.Encoding | None = None
        self._token_source = TokenSource.TIKTOKEN

        try:
            self._encoding = tiktoken.get_encoding(encoding_name)
        except Exception:
            if not allow_fallback:
                raise
            self._encoding = None
            self._token_source = TokenSource.DETERMINISTIC_FALLBACK

    @property
    def token_source(self) -> TokenSource:
        """Report whether exact tiktoken or the deterministic offline fallback is active."""
        return self._token_source

    @property
    def tokenizer_name(self) -> str:
        """Human-readable identifier of the active tokenizer."""
        if self._encoding is not None:
            return f"tiktoken:{self._encoding_name}"
        return "deterministic_regex_v1"

    def count_tokens(self, text: str) -> int:
        """Return exact (or explicitly labeled fallback) token count for a string."""
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text, disallowed_special=()))
        return len(_FALLBACK_TOKEN_PATTERN.findall(text))

    def count_messages(self, messages: Sequence[dict[str, str]]) -> int:
        """Estimate chat-message token count including lightweight role framing overhead."""
        total = 0
        for message in messages:
            total += 4  # per-message framing overhead
            for value in message.values():
                total += self.count_tokens(value)
        return total + (2 if messages else 0)

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Deterministically truncate text to at most max_tokens tokens."""
        if max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        if max_tokens == 0 or not text:
            return ""
        if self._encoding is not None:
            token_ids = self._encoding.encode(text, disallowed_special=())
            if len(token_ids) <= max_tokens:
                return text
            return self._encoding.decode(token_ids[:max_tokens])

        matches = list(_FALLBACK_TOKEN_PATTERN.finditer(text))
        if len(matches) <= max_tokens:
            return text
        cutoff = matches[max_tokens - 1].end()
        return text[:cutoff]

"""Deterministic offline feature-hashing embedding provider for tests and local CI."""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from context_compiler.embeddings.base import EmbeddingBatch, l2_normalize_rows
from context_compiler.tokenization import TokenCounter

_WORD_RE = re.compile(r"[a-z0-9]+")


class HashEmbeddingProvider:
    """Deterministic unit-norm n-gram feature-hashing embedder with zero external calls."""

    def __init__(
        self,
        *,
        dim: int = 256,
        model_name: str = "hash-ngram-256",
        token_counter: TokenCounter | None = None,
    ) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self._dim = dim
        self._model_name = model_name
        self._counter = token_counter or TokenCounter()

    @property
    def provider_name(self) -> str:
        return "hash"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatch:
        """Deterministically embed a batch of strings into L2-normalized float32 vectors."""
        if not texts:
            empty: NDArray[np.float32] = np.zeros((0, self._dim), dtype=np.float32)
            return EmbeddingBatch(
                vectors=empty,
                embed_tokens=0,
                token_source=self._counter.token_source,
                provider=self.provider_name,
                model=self._model_name,
                dim=self._dim,
            )

        matrix: NDArray[np.float32] = np.zeros((len(texts), self._dim), dtype=np.float32)
        total_tokens = 0
        for row_idx, text in enumerate(texts):
            total_tokens += self._counter.count_tokens(text)
            self._encode_into_row(text, matrix[row_idx])

        return EmbeddingBatch(
            vectors=l2_normalize_rows(matrix),
            embed_tokens=total_tokens,
            token_source=self._counter.token_source,
            provider=self.provider_name,
            model=self._model_name,
            dim=self._dim,
        )

    def embed_query(self, query: str) -> EmbeddingBatch:
        """Embed a single query string."""
        return self.embed_texts([query])

    def _encode_into_row(self, text: str, row: NDArray[np.float32]) -> None:
        words = _WORD_RE.findall(text.lower())
        if not words:
            return

        # Word unigrams (primary semantic overlap signal)
        for word in words:
            self._accumulate(row, f"w:{word}", 1.0)
            if len(word) >= 4:
                for idx in range(len(word) - 2):
                    self._accumulate(row, f"c3:{word[idx : idx + 3]}", 0.35)

        # Adjacent word bigrams (phrase specificity)
        for left, right in itertools.pairwise(words):
            self._accumulate(row, f"bg:{left}_{right}", 0.75)

    def _accumulate(self, row: NDArray[np.float32], feature: str, weight: float) -> None:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], byteorder="big") % self._dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        row[bucket] += np.float32(sign * weight)

"""Embedding provider protocol, batch container, and vector normalization helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from context_compiler.domain import TokenSource


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    """Normalized float32 embedding matrix paired with token accounting metadata."""

    vectors: NDArray[np.float32]
    embed_tokens: int
    token_source: TokenSource
    provider: str
    model: str
    dim: int


def l2_normalize_rows(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    """Return a C-contiguous float32 matrix whose non-zero rows have unit L2 norm."""
    arr = np.ascontiguousarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vectors must contain only finite float values")
    if arr.shape[0] == 0:
        return arr

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, np.float32(1.0))
    normalized = np.ascontiguousarray(arr / safe_norms, dtype=np.float32)
    return normalized


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol implemented by offline, local, and hosted embedding backends."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatch: ...

    def embed_query(self, query: str) -> EmbeddingBatch: ...

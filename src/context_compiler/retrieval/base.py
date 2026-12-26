"""VectorStore protocol and retrieval result schemas."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from context_compiler.domain import (
    Chunk,
    CorpusManifest,
    RetrievedChunk,
    StrictModel,
    TokenSource,
)


class IngestChunksResult(StrictModel):
    """Outcome summary returned when indexing chunks into a retriever."""

    added_count: int = Field(ge=0)
    skipped_count: int = Field(ge=0)
    embed_tokens: int = Field(ge=0)
    token_source: TokenSource


class RetrievalResult(StrictModel):
    """Ranked candidate chunks paired with query embedding tokens and retrieval latency."""

    chunks: list[RetrievedChunk] = Field(default_factory=list)
    embed_tokens: int = Field(default=0, ge=0)
    token_source: TokenSource = TokenSource.TIKTOKEN
    retrieve_ms: float = Field(default=0.0, ge=0.0)
    retrieval_method: str = Field(min_length=1)


@runtime_checkable
class VectorStore(Protocol):
    """Protocol for dense vector stores pinned to an explicit CorpusManifest."""

    @property
    def manifest(self) -> CorpusManifest: ...

    @property
    def size(self) -> int: ...

    def add_chunks(self, chunks: Sequence[Chunk], vectors: NDArray[np.float32]) -> int: ...

    def search(self, query_vector: NDArray[np.float32], *, top_k: int) -> list[RetrievedChunk]: ...

    def get_chunk(self, chunk_id: str) -> Chunk | None: ...

    def all_chunks(self) -> list[Chunk]: ...

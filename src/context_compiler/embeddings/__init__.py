"""Embedding provider interfaces and implementations."""

from context_compiler.embeddings.base import (
    EmbeddingBatch,
    EmbeddingProvider,
    l2_normalize_rows,
)
from context_compiler.embeddings.factory import build_embedding_provider
from context_compiler.embeddings.hash_provider import HashEmbeddingProvider
from context_compiler.embeddings.http_providers import (
    OllamaEmbeddingProvider,
    OpenAIEmbeddingProvider,
)

__all__ = [
    "EmbeddingBatch",
    "EmbeddingProvider",
    "HashEmbeddingProvider",
    "OllamaEmbeddingProvider",
    "OpenAIEmbeddingProvider",
    "build_embedding_provider",
    "l2_normalize_rows",
]

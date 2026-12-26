"""Factory for constructing configured EmbeddingProvider instances safely."""

from __future__ import annotations

import httpx

from context_compiler.config import Settings
from context_compiler.domain import ProviderRequestError
from context_compiler.embeddings.base import EmbeddingProvider
from context_compiler.embeddings.hash_provider import HashEmbeddingProvider
from context_compiler.embeddings.http_providers import (
    OllamaEmbeddingProvider,
    OpenAIEmbeddingProvider,
)
from context_compiler.tokenization import TokenCounter


def build_embedding_provider(
    settings: Settings,
    *,
    token_counter: TokenCounter | None = None,
    allow_billable: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> EmbeddingProvider:
    """Instantiate the configured EmbeddingProvider while enforcing opt-in safety guards."""
    counter = token_counter or TokenCounter()
    provider = settings.embedding_provider

    if provider == "hash":
        return HashEmbeddingProvider(
            dim=settings.embedding_dim,
            model_name=settings.embedding_model,
            token_counter=counter,
        )
    if provider == "openai":
        return OpenAIEmbeddingProvider(
            settings,
            allow_billable=allow_billable,
            token_counter=counter,
            transport=transport,
        )
    if provider == "ollama":
        return OllamaEmbeddingProvider(
            settings,
            token_counter=counter,
            transport=transport,
        )
    raise ProviderRequestError(
        f"Embedding provider {provider!r} is not installed in the base package. "
        "Use 'hash', 'ollama', or 'openai'."
    )

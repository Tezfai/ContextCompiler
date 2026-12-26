"""Guarded OpenAI and Ollama HTTP embedding adapters using httpx."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import httpx
import numpy as np
from numpy.typing import NDArray

from context_compiler.config import Settings
from context_compiler.domain import ProviderRequestError, TokenSource
from context_compiler.embeddings.base import EmbeddingBatch, l2_normalize_rows
from context_compiler.tokenization import TokenCounter


def _parse_openai_compatible_embeddings(
    *,
    payload: Any,
    texts: Sequence[str],
    expected_dim: int,
    provider_name: str,
    model_name: str,
    token_counter: TokenCounter,
) -> EmbeddingBatch:
    """Validate and parse an OpenAI-compatible /embeddings JSON payload."""
    if not isinstance(payload, dict):
        raise ProviderRequestError(
            f"{provider_name} embeddings response must be a JSON object, "
            f"got {type(payload).__name__}"
        )

    raw_data = payload.get("data")
    if not isinstance(raw_data, list):
        raise ProviderRequestError(f"{provider_name} embeddings response missing 'data' list.")
    if len(raw_data) != len(texts):
        raise ProviderRequestError(
            f"{provider_name} embeddings response returned {len(raw_data)} vectors "
            f"for {len(texts)} inputs."
        )

    indexed_vectors: dict[int, list[float]] = {}
    for pos, item in enumerate(raw_data):
        if not isinstance(item, dict):
            raise ProviderRequestError(
                f"{provider_name} embeddings item at position {pos} is not an object."
            )
        raw_index = item.get("index", pos)
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            raise ProviderRequestError(
                f"{provider_name} embeddings item at position {pos} has invalid 'index'."
            )
        if raw_index < 0 or raw_index >= len(texts) or raw_index in indexed_vectors:
            raise ProviderRequestError(
                f"{provider_name} embeddings response contains invalid or duplicate "
                f"index {raw_index}."
            )
        raw_embedding = item.get("embedding")
        if not isinstance(raw_embedding, list):
            raise ProviderRequestError(
                f"{provider_name} embeddings item {raw_index} missing 'embedding' list."
            )
        if len(raw_embedding) != expected_dim:
            raise ProviderRequestError(
                f"{provider_name} embeddings item {raw_index} returned dimension "
                f"{len(raw_embedding)}, expected {expected_dim}."
            )
        parsed_vec: list[float] = []
        for value in raw_embedding:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ProviderRequestError(
                    f"{provider_name} embeddings item {raw_index} contains non-numeric values."
                )
            fval = float(value)
            if not math.isfinite(fval):
                raise ProviderRequestError(
                    f"{provider_name} embeddings item {raw_index} contains non-finite float values."
                )
            parsed_vec.append(fval)
        indexed_vectors[raw_index] = parsed_vec

    ordered = [indexed_vectors[i] for i in range(len(texts))]
    matrix: NDArray[np.float32] = np.asarray(ordered, dtype=np.float32)

    embed_tokens, token_source = _extract_usage_tokens(
        payload.get("usage"),
        texts=texts,
        token_counter=token_counter,
    )

    return EmbeddingBatch(
        vectors=l2_normalize_rows(matrix),
        embed_tokens=embed_tokens,
        token_source=token_source,
        provider=provider_name,
        model=model_name,
        dim=expected_dim,
    )


def _extract_usage_tokens(
    usage: Any,
    *,
    texts: Sequence[str],
    token_counter: TokenCounter,
) -> tuple[int, TokenSource]:
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "total_tokens"):
            raw_val = usage.get(key)
            if not isinstance(raw_val, bool) and isinstance(raw_val, int) and raw_val >= 0:
                return raw_val, TokenSource.PROVIDER_USAGE
    fallback_count = sum(token_counter.count_tokens(t) for t in texts)
    return fallback_count, token_counter.token_source


def _post_embeddings(
    *,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    provider_name: str,
    timeout_seconds: float,
    transport: httpx.BaseTransport | None,
) -> Any:
    """Execute a bounded POST request and translate HTTP/JSON failures without leaking secrets."""
    try:
        with httpx.Client(timeout=timeout_seconds, transport=transport) as client:
            response = client.post(url, headers=headers, json=body)
    except httpx.TimeoutException as exc:
        raise ProviderRequestError(
            f"{provider_name} embeddings request timed out after {timeout_seconds}s."
        ) from exc
    except httpx.HTTPError as exc:
        raise ProviderRequestError(
            f"{provider_name} embeddings transport error: {exc.__class__.__name__}"
        ) from exc

    if response.status_code == 429:
        retry_after = response.headers.get("retry-after")
        suffix = f" (retry-after={retry_after}s)" if retry_after else ""
        raise ProviderRequestError(
            f"{provider_name} embeddings rate limited with HTTP 429{suffix}."
        )
    if response.status_code >= 400:
        raise ProviderRequestError(
            f"{provider_name} embeddings request failed with HTTP {response.status_code}."
        )

    try:
        return response.json()
    except ValueError as exc:
        raise ProviderRequestError(
            f"{provider_name} embeddings response body is not valid JSON."
        ) from exc


class OpenAIEmbeddingProvider:
    """Opt-in billable OpenAI embeddings adapter enforcing ALLOW_BILLABLE_LLM + explicit flag."""

    def __init__(
        self,
        settings: Settings,
        *,
        allow_billable: bool = False,
        model_name: str | None = None,
        embedding_dim: int | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 30.0,
        token_counter: TokenCounter | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        settings.assert_provider_allowed("openai", allow_billable_flag=allow_billable)
        if (
            settings.openai_api_key is None
            or not settings.openai_api_key.get_secret_value().strip()
        ):
            raise ProviderRequestError(
                "OPENAI_API_KEY must be configured in local .env to use OpenAIEmbeddingProvider."
            )
        self._settings = settings
        self._allow_billable = allow_billable
        self._model_name = model_name or settings.embedding_model
        self._dim = embedding_dim or settings.embedding_dim
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._counter = token_counter or TokenCounter()
        self._transport = transport

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatch:
        self._settings.assert_provider_allowed("openai", allow_billable_flag=self._allow_billable)
        if not texts:
            return EmbeddingBatch(
                vectors=np.zeros((0, self._dim), dtype=np.float32),
                embed_tokens=0,
                token_source=self._counter.token_source,
                provider=self.provider_name,
                model=self._model_name,
                dim=self._dim,
            )

        if self._settings.openai_api_key is None:
            raise ProviderRequestError(
                "OPENAI_API_KEY must be configured in local .env to use OpenAIEmbeddingProvider."
            )
        api_key = self._settings.openai_api_key.get_secret_value()
        payload = _post_embeddings(
            url=f"{self._base_url}/embeddings",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            body={"model": self._model_name, "input": list(texts)},
            provider_name=self.provider_name,
            timeout_seconds=self._timeout_seconds,
            transport=self._transport,
        )
        return _parse_openai_compatible_embeddings(
            payload=payload,
            texts=texts,
            expected_dim=self._dim,
            provider_name=self.provider_name,
            model_name=self._model_name,
            token_counter=self._counter,
        )

    def embed_query(self, query: str) -> EmbeddingBatch:
        return self.embed_texts([query])


class OllamaEmbeddingProvider:
    """Opt-in local Ollama OpenAI-compatible embeddings adapter enforcing ALLOW_LOCAL_LLM=true."""

    def __init__(
        self,
        settings: Settings,
        *,
        model_name: str | None = None,
        embedding_dim: int | None = None,
        timeout_seconds: float = 30.0,
        token_counter: TokenCounter | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        settings.assert_provider_allowed("ollama")
        self._settings = settings
        self._model_name = model_name or settings.embedding_model
        self._dim = embedding_dim or settings.embedding_dim
        self._base_url = settings.ollama_base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._counter = token_counter or TokenCounter()
        self._transport = transport

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatch:
        self._settings.assert_provider_allowed("ollama")
        if not texts:
            return EmbeddingBatch(
                vectors=np.zeros((0, self._dim), dtype=np.float32),
                embed_tokens=0,
                token_source=self._counter.token_source,
                provider=self.provider_name,
                model=self._model_name,
                dim=self._dim,
            )

        payload = _post_embeddings(
            url=f"{self._base_url}/embeddings",
            headers={"Content-Type": "application/json"},
            body={"model": self._model_name, "input": list(texts)},
            provider_name=self.provider_name,
            timeout_seconds=self._timeout_seconds,
            transport=self._transport,
        )
        return _parse_openai_compatible_embeddings(
            payload=payload,
            texts=texts,
            expected_dim=self._dim,
            provider_name=self.provider_name,
            model_name=self._model_name,
            token_counter=self._counter,
        )

    def embed_query(self, query: str) -> EmbeddingBatch:
        return self.embed_texts([query])

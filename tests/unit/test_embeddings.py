"""Offline unit tests for HashEmbeddingProvider and MockTransport HTTP embedding adapters."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest
from pydantic import SecretStr

from context_compiler.config import Settings
from context_compiler.domain import (
    BillableProviderDisabledError,
    LocalProviderDisabledError,
    ProviderRequestError,
    TokenSource,
)
from context_compiler.embeddings import (
    HashEmbeddingProvider,
    OllamaEmbeddingProvider,
    OpenAIEmbeddingProvider,
    build_embedding_provider,
)


def test_hash_embedding_provider_determinism_unit_norm_and_overlap_ranking() -> None:
    provider = HashEmbeddingProvider(dim=128)
    empty = provider.embed_texts([])
    assert empty.vectors.shape == (0, 128)
    assert empty.embed_tokens == 0

    docs = [
        "Contract renewal requires 60 calendar days written notice prior to expiration.",
        "Bananas and tropical mangoes grow in humid coastal orchards.",
    ]
    batch_a = provider.embed_texts(docs)
    batch_b = provider.embed_texts(docs)

    assert np.array_equal(batch_a.vectors, batch_b.vectors)
    assert batch_a.vectors.shape == (2, 128)
    assert batch_a.embed_tokens > 0
    norms = np.linalg.norm(batch_a.vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    query_vec = provider.embed_query("renewal written notice days").vectors[0]
    sim_relevant = float(np.dot(batch_a.vectors[0], query_vec))
    sim_irrelevant = float(np.dot(batch_a.vectors[1], query_vec))
    assert sim_relevant > sim_irrelevant


def test_openai_embedding_provider_billable_guard_and_secret_safety() -> None:
    secret_key = "sk-test-never-leak-this-secret-999"

    # Disabled in env -> rejected even with allow_billable=True
    disabled_settings = Settings(
        _env_file=None,
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        embedding_dim=8,
        allow_billable_llm=False,
        openai_api_key=SecretStr(secret_key),
    )
    with pytest.raises(BillableProviderDisabledError):
        OpenAIEmbeddingProvider(disabled_settings, allow_billable=True)

    # Enabled in env, missing explicit allow_billable flag -> rejected
    env_only_settings = Settings(
        _env_file=None,
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        embedding_dim=8,
        allow_billable_llm=True,
        openai_api_key=SecretStr(secret_key),
    )
    with pytest.raises(BillableProviderDisabledError):
        OpenAIEmbeddingProvider(env_only_settings, allow_billable=False)

    # Enabled + flag, missing API key -> rejected
    missing_key_settings = Settings(
        _env_file=None,
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        embedding_dim=8,
        allow_billable_llm=True,
        openai_api_key=None,
    )
    with pytest.raises(ProviderRequestError, match="OPENAI_API_KEY"):
        OpenAIEmbeddingProvider(missing_key_settings, allow_billable=True)


def test_openai_embedding_provider_mock_transport_success_and_missing_usage() -> None:
    secret_key = "sk-test-never-leak-this-secret-111"
    settings = Settings(
        _env_file=None,
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        embedding_dim=8,
        allow_billable_llm=True,
        openai_api_key=SecretStr(secret_key),
    )

    def _handler_with_usage(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {secret_key}"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "text-embedding-3-small"
        assert len(body["input"]) == 2
        # Return out-of-order indices to confirm index sorting works
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 17, "total_tokens": 17},
            },
        )

    provider = OpenAIEmbeddingProvider(
        settings,
        allow_billable=True,
        transport=httpx.MockTransport(_handler_with_usage),
    )
    batch = provider.embed_texts(["first text", "second text"])
    assert batch.embed_tokens == 17
    assert batch.token_source == TokenSource.PROVIDER_USAGE
    assert np.allclose(batch.vectors[0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(batch.vectors[1], [0.0, 0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)

    # Missing usage field falls back cleanly to local TokenCounter
    def _handler_no_usage(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}]},
        )

    no_usage_provider = OpenAIEmbeddingProvider(
        settings,
        allow_billable=True,
        transport=httpx.MockTransport(_handler_no_usage),
    )
    fallback_batch = no_usage_provider.embed_query("missing usage test")
    assert fallback_batch.embed_tokens > 0
    assert fallback_batch.token_source != TokenSource.PROVIDER_USAGE


@pytest.mark.parametrize(
    ("status_code", "headers", "body_bytes", "expected_msg"),
    [
        (429, {"Retry-After": "12"}, b'{"error":"rate limit"}', "429"),
        (500, {}, b"internal error", "HTTP 500"),
        (401, {}, b'{"error":"bad key"}', "HTTP 401"),
        (200, {}, b"not-json{{{", "not valid JSON"),
        (200, {}, b'{"wrong_key": []}', "missing 'data'"),
        (200, {}, b'{"data": []}', "returned 0 vectors"),
        (
            200,
            {},
            b'{"data": [{"index": 0, "embedding": [1.0, 2.0]}]}',
            "dimension 2, expected 8",
        ),
        (
            200,
            {},
            b'{"data": [{"index": 0, "embedding": [1.0, "bad", 0, 0, 0, 0, 0, 0]}]}',
            "non-numeric",
        ),
    ],
)
def test_openai_embedding_provider_handles_http_and_malformed_responses_without_leaking_key(
    status_code: int,
    headers: dict[str, str],
    body_bytes: bytes,
    expected_msg: str,
) -> None:
    secret_key = "sk-super-secret-must-not-appear"
    settings = Settings(
        _env_file=None,
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        embedding_dim=8,
        allow_billable_llm=True,
        openai_api_key=SecretStr(secret_key),
    )

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, headers=headers, content=body_bytes)

    provider = OpenAIEmbeddingProvider(
        settings,
        allow_billable=True,
        transport=httpx.MockTransport(_handler),
    )
    with pytest.raises(ProviderRequestError) as exc_info:
        provider.embed_query("test query")

    message = str(exc_info.value)
    assert expected_msg in message
    assert secret_key not in message


def test_ollama_embedding_provider_guard_timeout_and_factory() -> None:
    disabled_settings = Settings(
        _env_file=None,
        embedding_provider="ollama",
        embedding_model="nomic-embed-text",
        embedding_dim=8,
        allow_local_llm=False,
    )
    with pytest.raises(LocalProviderDisabledError):
        build_embedding_provider(disabled_settings)

    enabled_settings = Settings(
        _env_file=None,
        embedding_provider="ollama",
        embedding_model="nomic-embed-text",
        embedding_dim=8,
        allow_local_llm=True,
    )

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/embeddings")
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]}]},
        )

    provider = build_embedding_provider(
        enabled_settings,
        transport=httpx.MockTransport(_ok_handler),
    )
    assert isinstance(provider, OllamaEmbeddingProvider)
    batch = provider.embed_query("local test")
    assert np.allclose(batch.vectors[0], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)
    assert batch.embed_tokens > 0

    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout", request=request)

    timeout_provider = OllamaEmbeddingProvider(
        enabled_settings,
        transport=httpx.MockTransport(_timeout_handler),
    )
    with pytest.raises(ProviderRequestError, match="timed out"):
        timeout_provider.embed_query("timeout query")

    # Default hash provider via factory
    default_provider = build_embedding_provider(Settings(_env_file=None))
    assert isinstance(default_provider, HashEmbeddingProvider)

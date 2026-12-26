"""Unit tests for Settings safety guards, secret masking, and versioned model pricing."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from context_compiler.config import PRICING_VERSION, PricingCatalog, Settings
from context_compiler.domain import (
    BillableProviderDisabledError,
    LocalProviderDisabledError,
    UnknownModelPricingError,
)


def test_settings_offline_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.allow_billable_llm is False
    assert settings.allow_local_llm is False
    assert settings.embedding_provider == "hash"
    assert settings.compiler_llm_provider == "scripted"
    assert settings.agent_llm_provider == "scripted"


def test_settings_forbid_unknown_fields_and_invalid_chunk_overlap() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, unknown_setting="nope")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            chunk_size_tokens=128,
            chunk_overlap_tokens=128,
        )


def test_settings_mask_secrets_in_repr_and_safe_summary() -> None:
    openai_secret = "sk-test-super-secret-value-12345"
    anthropic_secret = "sk-ant-test-super-secret-67890"
    db_secret = "postgresql+psycopg://user:db_super_secret@127.0.0.1:5432/db"

    settings = Settings(
        _env_file=None,
        openai_api_key=SecretStr(openai_secret),
        anthropic_api_key=SecretStr(anthropic_secret),
        database_url=SecretStr(db_secret),
    )

    rendered = f"{settings!r}\n{settings!s}\n{settings.safe_summary()!r}"
    assert openai_secret not in rendered
    assert anthropic_secret not in rendered
    assert "db_super_secret" not in rendered

    summary = settings.safe_summary()
    assert summary["openai_key_configured"] is True
    assert summary["anthropic_key_configured"] is True
    assert summary["database_configured"] is True


def test_provider_guards_fail_closed_without_explicit_opt_in() -> None:
    settings = Settings(_env_file=None)

    # Offline providers are always allowed
    settings.assert_provider_allowed("hash")
    settings.assert_provider_allowed("scripted")

    # Billable providers require BOTH env setting and explicit flag
    with pytest.raises(BillableProviderDisabledError):
        settings.assert_provider_allowed("openai", allow_billable_flag=False)
    with pytest.raises(BillableProviderDisabledError):
        settings.assert_provider_allowed("openai", allow_billable_flag=True)

    env_enabled = Settings(_env_file=None, allow_billable_llm=True)
    with pytest.raises(BillableProviderDisabledError):
        env_enabled.assert_provider_allowed("anthropic", allow_billable_flag=False)
    env_enabled.assert_provider_allowed("openai", allow_billable_flag=True)
    env_enabled.assert_provider_allowed("anthropic", allow_billable_flag=True)

    # Local server provider requires ALLOW_LOCAL_LLM=true
    with pytest.raises(LocalProviderDisabledError):
        settings.assert_provider_allowed("ollama")
    local_enabled = Settings(_env_file=None, allow_local_llm=True)
    local_enabled.assert_provider_allowed("ollama")


def test_pricing_catalog_end_to_end_usd_calculation() -> None:
    catalog = PricingCatalog()
    assert catalog.version == PRICING_VERSION
    assert "gpt-4o-mini" in catalog.list_models()

    # Offline / local models cost $0
    assert (
        catalog.estimate_end_to_end_usd(
            embed_model="hash-ngram-256",
            embed_tokens=500,
            compiler_model="scripted-compiler-v1",
            compiler_input_tokens=2000,
            compiler_output_tokens=250,
            agent_model="scripted-agent-v1",
            agent_input_tokens=300,
            agent_output_tokens=100,
        )
        == 0.0
    )

    # Asymmetric hosted pairing: text-embedding-3-small + gpt-4o-mini compiler + gpt-4o agent
    # embed: 1_000 / 1e6 * 0.02 = 0.00002
    # compiler: 2_000 / 1e6 * 0.15 + 200 / 1e6 * 0.60 = 0.0003 + 0.00012 = 0.00042
    # agent: 300 / 1e6 * 2.50 + 100 / 1e6 * 10.00 = 0.00075 + 0.001 = 0.00175
    # total = 0.00219
    usd = catalog.estimate_end_to_end_usd(
        embed_model="text-embedding-3-small",
        embed_tokens=1_000,
        compiler_model="gpt-4o-mini",
        compiler_input_tokens=2_000,
        compiler_output_tokens=200,
        agent_model="gpt-4o",
        agent_input_tokens=300,
        agent_output_tokens=100,
    )
    assert usd == pytest.approx(0.00219, rel=0.0, abs=1e-8)


def test_pricing_catalog_rejects_unknown_model_and_negative_tokens() -> None:
    catalog = PricingCatalog()
    with pytest.raises(UnknownModelPricingError):
        catalog.get("nonexistent-model-x")

    with pytest.raises(ValueError, match="must be >= 0"):
        catalog.estimate_end_to_end_usd(
            embed_model="hash-ngram-256",
            embed_tokens=-1,
            compiler_model="scripted-compiler-v1",
            agent_model="scripted-agent-v1",
        )

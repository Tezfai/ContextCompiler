"""Application configuration with offline-first defaults and billable provider guards."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from context_compiler.domain.errors import (
    BillableProviderDisabledError,
    LocalProviderDisabledError,
)
from context_compiler.domain.models import (
    CompilerMode,
    FallbackPolicy,
    OptimizeMetric,
    SummaryStyle,
)

EmbeddingProviderName = Literal["hash", "sentence_transformers", "ollama", "openai"]
LLMProviderName = Literal["scripted", "ollama", "openai", "anthropic"]
AppEnv = Literal["development", "test", "production"]

BILLABLE_PROVIDERS: frozenset[str] = frozenset({"openai", "anthropic"})
LOCAL_SERVER_PROVIDERS: frozenset[str] = frozenset({"ollama"})


class Settings(BaseSettings):
    """Typed environment settings with strict unknown-key rejection and secret masking."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        case_sensitive=False,
    )

    # 1. Runtime & API
    app_env: AppEnv = "development"
    log_level: str = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)

    # 2. Persistence & Local Storage
    database_url: SecretStr | None = None
    vector_index_dir: Path = Path(".local/indexes")

    # 3. Provider Safety Guards (Offline-By-Default)
    allow_billable_llm: bool = False
    allow_local_llm: bool = False

    # 4. Embedding Provider
    embedding_provider: EmbeddingProviderName = "hash"
    embedding_model: str = "hash-ngram-256"
    embedding_dim: int = Field(default=256, ge=8, le=8192)

    # 5. Compiler & Agent LLM Providers
    compiler_llm_provider: LLMProviderName = "scripted"
    compiler_llm_model: str = "scripted-compiler-v1"
    compiler_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    agent_llm_provider: LLMProviderName = "scripted"
    agent_llm_model: str = "scripted-agent-v1"
    agent_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # 6. Chunking, Retrieval & Compilation Defaults
    chunk_size_tokens: int = Field(default=384, ge=32, le=4096)
    chunk_overlap_tokens: int = Field(default=64, ge=0, le=1024)
    retriever_top_k: int = Field(default=5, ge=1, le=100)
    retriever_hybrid_enabled: bool = True
    retriever_rrf_k: int = Field(default=60, ge=1, le=1000)

    default_compiler_mode: CompilerMode = CompilerMode.RETRIEVAL_SUMMARY
    default_summary_style: SummaryStyle = SummaryStyle.EXTRACTIVE
    default_target_compiled_tokens: int = Field(default=250, ge=32, le=16000)

    # 7. Cost-Benefit Gate & Provenance Verifier Policies
    gate_min_compile_tokens: int = Field(default=600, ge=0)
    gate_min_net_savings_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    gate_optimize_metric: OptimizeMetric = OptimizeMetric.USD
    gate_default_reuse_turns: int = Field(default=1, ge=1, le=100)
    verifier_min_grounding_score: float = Field(default=0.80, ge=0.0, le=1.0)
    verifier_fallback_policy: FallbackPolicy = FallbackPolicy.EXTRACTIVE

    # 8. Optional Local / Hosted Provider Endpoints & Credentials
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    @model_validator(mode="after")
    def _validate_chunking_bounds(self) -> Settings:
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be strictly less than chunk_size_tokens")
        return self

    def assert_provider_allowed(
        self,
        provider_name: str,
        *,
        allow_billable_flag: bool = False,
    ) -> None:
        """Fail closed if a billable or local-server provider is used without opt-in."""
        normalized = provider_name.strip().lower()
        if normalized in BILLABLE_PROVIDERS:
            if not (self.allow_billable_llm and allow_billable_flag):
                raise BillableProviderDisabledError(
                    f"Billable provider {provider_name!r} is disabled. "
                    "Both ALLOW_BILLABLE_LLM=true and explicit allow_billable_flag=True "
                    "(--allow-billable) are required."
                )
        elif normalized in LOCAL_SERVER_PROVIDERS and not self.allow_local_llm:
            raise LocalProviderDisabledError(
                f"Local LLM provider {provider_name!r} is disabled. "
                "Set ALLOW_LOCAL_LLM=true to permit local server calls."
            )

    def safe_summary(self) -> dict[str, object]:
        """Return a non-secret configuration snapshot safe for diagnostics and logs."""
        return {
            "app_env": self.app_env,
            "api_host": self.api_host,
            "api_port": self.api_port,
            "database_configured": self.database_url is not None,
            "vector_index_dir": str(self.vector_index_dir),
            "allow_billable_llm": self.allow_billable_llm,
            "allow_local_llm": self.allow_local_llm,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "compiler_llm_provider": self.compiler_llm_provider,
            "compiler_llm_model": self.compiler_llm_model,
            "agent_llm_provider": self.agent_llm_provider,
            "agent_llm_model": self.agent_llm_model,
            "default_compiler_mode": self.default_compiler_mode.value,
            "default_summary_style": self.default_summary_style.value,
            "gate_min_compile_tokens": self.gate_min_compile_tokens,
            "gate_min_net_savings_ratio": self.gate_min_net_savings_ratio,
            "gate_optimize_metric": self.gate_optimize_metric.value,
            "verifier_min_grounding_score": self.verifier_min_grounding_score,
            "verifier_fallback_policy": self.verifier_fallback_policy.value,
            "openai_key_configured": self.openai_api_key is not None,
            "anthropic_key_configured": self.anthropic_api_key is not None,
        }

"""Versioned local model pricing table for repeatable cost accounting."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from context_compiler.domain.errors import UnknownModelPricingError

PRICING_VERSION = "2026-12-26.v1"


class ModelPricing(BaseModel):
    """Per-million-token USD pricing rates for a specific model identifier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    input_per_1m_usd: float = Field(ge=0.0)
    output_per_1m_usd: float = Field(ge=0.0)
    embed_per_1m_usd: float = Field(default=0.0, ge=0.0)
    is_billable: bool = False


DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    # Offline deterministic test/dev providers ($0)
    "scripted-compiler-v1": ModelPricing(
        model="scripted-compiler-v1",
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        is_billable=False,
    ),
    "scripted-agent-v1": ModelPricing(
        model="scripted-agent-v1",
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        is_billable=False,
    ),
    "hash-ngram-256": ModelPricing(
        model="hash-ngram-256",
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        embed_per_1m_usd=0.0,
        is_billable=False,
    ),
    # Local open-weight models via Ollama / sentence-transformers ($0 API cost)
    "qwen2.5:7b": ModelPricing(
        model="qwen2.5:7b",
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        is_billable=False,
    ),
    "qwen3:4b": ModelPricing(
        model="qwen3:4b",
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        is_billable=False,
    ),
    "llama3.1:8b": ModelPricing(
        model="llama3.1:8b",
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        is_billable=False,
    ),
    "nomic-embed-text": ModelPricing(
        model="nomic-embed-text",
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        embed_per_1m_usd=0.0,
        is_billable=False,
    ),
    "BAAI/bge-small-en-v1.5": ModelPricing(
        model="BAAI/bge-small-en-v1.5",
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        embed_per_1m_usd=0.0,
        is_billable=False,
    ),
    # Hosted billable reference models (versioned snapshot for deterministic ROI math)
    "text-embedding-3-small": ModelPricing(
        model="text-embedding-3-small",
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        embed_per_1m_usd=0.02,
        is_billable=True,
    ),
    "text-embedding-3-large": ModelPricing(
        model="text-embedding-3-large",
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        embed_per_1m_usd=0.13,
        is_billable=True,
    ),
    "gpt-3.5-turbo": ModelPricing(
        model="gpt-3.5-turbo",
        input_per_1m_usd=0.50,
        output_per_1m_usd=1.50,
        is_billable=True,
    ),
    "gpt-4o-mini": ModelPricing(
        model="gpt-4o-mini",
        input_per_1m_usd=0.15,
        output_per_1m_usd=0.60,
        is_billable=True,
    ),
    "gpt-4.1-mini": ModelPricing(
        model="gpt-4.1-mini",
        input_per_1m_usd=0.40,
        output_per_1m_usd=1.60,
        is_billable=True,
    ),
    "gpt-4o": ModelPricing(
        model="gpt-4o",
        input_per_1m_usd=2.50,
        output_per_1m_usd=10.00,
        is_billable=True,
    ),
    "gpt-4.1": ModelPricing(
        model="gpt-4.1",
        input_per_1m_usd=2.00,
        output_per_1m_usd=8.00,
        is_billable=True,
    ),
    "claude-3-5-haiku": ModelPricing(
        model="claude-3-5-haiku",
        input_per_1m_usd=0.80,
        output_per_1m_usd=4.00,
        is_billable=True,
    ),
    "claude-3-5-sonnet": ModelPricing(
        model="claude-3-5-sonnet",
        input_per_1m_usd=3.00,
        output_per_1m_usd=15.00,
        is_billable=True,
    ),
}


class PricingCatalog:
    """Lookup and USD estimation helper backed by a versioned local pricing table."""

    def __init__(
        self,
        *,
        version: str = PRICING_VERSION,
        models: dict[str, ModelPricing] | None = None,
    ) -> None:
        self.version = version
        self._models: dict[str, ModelPricing] = dict(
            DEFAULT_MODEL_PRICING if models is None else models
        )

    def get(self, model: str) -> ModelPricing:
        """Return pricing entry for a model or fail closed with UnknownModelPricingError."""
        entry = self._models.get(model)
        if entry is None:
            raise UnknownModelPricingError(
                f"No pricing entry configured for model {model!r} in catalog {self.version!r}"
            )
        return entry

    def list_models(self) -> tuple[str, ...]:
        """Return sorted model identifiers in this pricing catalog."""
        return tuple(sorted(self._models))

    def estimate_end_to_end_usd(
        self,
        *,
        embed_model: str,
        embed_tokens: int = 0,
        compiler_model: str,
        compiler_input_tokens: int = 0,
        compiler_output_tokens: int = 0,
        agent_model: str,
        agent_input_tokens: int = 0,
        agent_output_tokens: int = 0,
    ) -> float:
        """Compute exact estimated USD across embedding, compiler, and agent stages."""
        for name, value in (
            ("embed_tokens", embed_tokens),
            ("compiler_input_tokens", compiler_input_tokens),
            ("compiler_output_tokens", compiler_output_tokens),
            ("agent_input_tokens", agent_input_tokens),
            ("agent_output_tokens", agent_output_tokens),
        ):
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")

        embed_rate = self.get(embed_model)
        compiler_rate = self.get(compiler_model)
        agent_rate = self.get(agent_model)

        embed_cost = (embed_tokens / 1_000_000) * embed_rate.embed_per_1m_usd
        compiler_cost = (compiler_input_tokens / 1_000_000) * compiler_rate.input_per_1m_usd + (
            compiler_output_tokens / 1_000_000
        ) * compiler_rate.output_per_1m_usd
        agent_cost = (agent_input_tokens / 1_000_000) * agent_rate.input_per_1m_usd + (
            agent_output_tokens / 1_000_000
        ) * agent_rate.output_per_1m_usd
        return round(embed_cost + compiler_cost + agent_cost, 8)

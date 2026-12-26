"""Strict Pydantic v2 domain models for ContextCompiler."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from context_compiler.domain.errors import EmbeddingCompatibilityError

CHUNKER_VERSION = "chunker-v1"


class SourceType(StrEnum):
    TEXT = "text"
    MARKDOWN = "markdown"
    PDF = "pdf"
    HTML = "html"
    CONVERSATION = "conversation"


class CompilerMode(StrEnum):
    RETRIEVAL_SUMMARY = "retrieval_summary"
    MINIMAL_FACTS = "minimal_facts"
    EXTRACTIVE_ONLY = "extractive_only"
    PASSTHROUGH = "passthrough"


class SummaryStyle(StrEnum):
    EXTRACTIVE = "extractive"
    ABSTRACTIVE = "abstractive"


class OutputFormat(StrEnum):
    STRUCTURED_BULLETS = "structured_bullets"
    JSON_FACTS = "json_facts"
    COMPACT_PROSE = "compact_prose"


class OptimizeMetric(StrEnum):
    # LLM token metric identifier (not a credential)
    TOKEN = "token"  # nosec B105
    USD = "usd"
    BOTH = "both"


class FallbackPolicy(StrEnum):
    EXTRACTIVE = "extractive"
    PASSTHROUGH = "passthrough"
    STRICT_ERROR = "strict_error"


class TokenSource(StrEnum):
    PROVIDER_USAGE = "provider_usage"
    TIKTOKEN = "tiktoken"
    DETERMINISTIC_FALLBACK = "deterministic_fallback"


class FactRelevance(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class BypassReason(StrEnum):
    NONE = "none"
    EXPLICIT_BYPASS = "explicit_bypass"
    NUANCE_SENSITIVE_GUARD = "nuance_sensitive_guard"
    # LLM token threshold bypass code (not a credential)
    BELOW_MIN_TOKEN_FLOOR = "below_min_token_floor"  # nosec B105
    INSUFFICIENT_ESTIMATED_SAVINGS = "insufficient_estimated_savings"
    EXCEEDS_AGENT_BUDGET = "exceeds_agent_budget"


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(tz=UTC)


def compute_content_sha256(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest for UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_chunk_id(
    *,
    source_uri: str,
    source_revision: str,
    char_start: int,
    char_end: int,
    text: str,
) -> str:
    """Generate a deterministic, content-addressed chunk ID."""
    if char_start < 0 or char_end <= char_start:
        raise ValueError("char_start must be >= 0 and char_end must be > char_start")
    normalized = " ".join(text.split())
    payload = f"{source_uri}|{source_revision}|{char_start}|{char_end}|{normalized}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"chk_{digest[:12]}"


class StrictModel(BaseModel):
    """Base schema enforcing strict extra-key rejection."""

    model_config = ConfigDict(extra="forbid")


class CorpusManifest(StrictModel):
    """Pinned compatibility manifest for a FAISS index corpus."""

    corpus_id: str = Field(min_length=1)
    embedding_provider: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    embedding_dim: int = Field(ge=1)
    chunker_version: str = Field(default=CHUNKER_VERSION, min_length=1)
    created_at: datetime = Field(default_factory=utc_now)

    def assert_compatible(
        self,
        *,
        embedding_provider: str,
        embedding_model: str,
        embedding_dim: int,
        chunker_version: str = CHUNKER_VERSION,
    ) -> None:
        """Fail closed if active embedding or chunker configuration mismatches the manifest."""
        mismatches: list[str] = []
        if self.embedding_provider != embedding_provider:
            mismatches.append(
                f"embedding_provider={embedding_provider!r} != {self.embedding_provider!r}"
            )
        if self.embedding_model != embedding_model:
            mismatches.append(f"embedding_model={embedding_model!r} != {self.embedding_model!r}")
        if self.embedding_dim != embedding_dim:
            mismatches.append(f"embedding_dim={embedding_dim} != {self.embedding_dim}")
        if self.chunker_version != chunker_version:
            mismatches.append(f"chunker_version={chunker_version!r} != {self.chunker_version!r}")
        if mismatches:
            detail = "; ".join(mismatches)
            raise EmbeddingCompatibilityError(
                f"Corpus {self.corpus_id!r} index compatibility mismatch: {detail}"
            )


class Document(StrictModel):
    """Registered source document or conversation thread."""

    document_id: str = Field(min_length=1)
    corpus_id: str = Field(min_length=1)
    source_uri: str = Field(min_length=1)
    source_type: SourceType
    source_revision: str = Field(default="v1", min_length=1)
    content_sha256: str = Field(min_length=64, max_length=64)
    raw_token_count: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class Chunk(StrictModel):
    """Immutable token-measured source chunk with exact character offsets."""

    chunk_id: str = Field(pattern=r"^chk_[0-9a-f]{12}$")
    document_id: str = Field(min_length=1)
    source_uri: str = Field(min_length=1)
    source_type: SourceType
    chunk_index: int = Field(ge=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=1)
    token_count: int = Field(ge=1)
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_span(self) -> Chunk:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be strictly greater than char_start")
        if not self.text.strip():
            raise ValueError("chunk text must not be blank")
        return self


class RetrievedChunk(StrictModel):
    """Ranked chunk returned by a retriever."""

    chunk: Chunk
    rank: int = Field(ge=1)
    score: float
    retrieval_method: str = Field(min_length=1)


class ProvenanceItem(StrictModel):
    """Single compiled summary bullet or minimal extracted fact with mandatory citations."""

    item_id: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    source_chunk_ids: list[str] = Field(min_length=1)
    verbatim_quote: str | None = None
    relevance: FactRelevance = FactRelevance.HIGH
    quote_verified: bool | None = None

    @model_validator(mode="after")
    def _validate_citations(self) -> ProvenanceItem:
        if not self.statement.strip():
            raise ValueError("statement must not be blank")
        deduped = list(dict.fromkeys(cid.strip() for cid in self.source_chunk_ids if cid.strip()))
        if not deduped:
            raise ValueError("source_chunk_ids must contain at least one non-blank chunk ID")
        self.source_chunk_ids = deduped
        return self


class ProvenanceManifest(StrictModel):
    """Verifiable mapping between compiled output items and retrieved candidate chunks."""

    compiled_context_id: str = Field(min_length=1)
    candidate_chunk_ids: list[str] = Field(default_factory=list)
    used_chunk_ids: list[str] = Field(default_factory=list)
    items: list[ProvenanceItem] = Field(default_factory=list)
    grounding_score: float = Field(ge=0.0, le=1.0)
    uncited_claims_count: int = Field(default=0, ge=0)
    orphan_chunk_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_orphan_consistency(self) -> ProvenanceManifest:
        candidate_set = set(self.candidate_chunk_ids)
        detected_orphans = sorted(
            {
                cid
                for item in self.items
                for cid in item.source_chunk_ids
                if cid not in candidate_set
            }
        )
        recorded_orphans = sorted(set(self.orphan_chunk_ids))
        if detected_orphans and not set(detected_orphans).issubset(set(recorded_orphans)):
            raise ValueError(
                f"Orphan chunk IDs present in items must be recorded in orphan_chunk_ids: "
                f"{detected_orphans}"
            )
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_orphan_citations(self) -> bool:
        """Return True if any compiled item references a chunk outside the candidate set."""
        return len(self.orphan_chunk_ids) > 0


class LatencyBreakdown(StrictModel):
    """Per-stage wall-clock latency in milliseconds."""

    retrieve_ms: float = Field(default=0.0, ge=0.0)
    compile_ms: float = Field(default=0.0, ge=0.0)
    verify_ms: float = Field(default=0.0, ge=0.0)
    agent_ms: float = Field(default=0.0, ge=0.0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_ms(self) -> float:
        return round(self.retrieve_ms + self.compile_ms + self.verify_ms + self.agent_ms, 3)


class TokenLedger(StrictModel):
    """True end-to-end token, LLM call, latency, and USD cost ledger."""

    embed_tokens: int = Field(default=0, ge=0)
    compiler_input_tokens: int = Field(default=0, ge=0)
    compiler_output_tokens: int = Field(default=0, ge=0)
    agent_input_tokens: int = Field(default=0, ge=0)
    agent_output_tokens: int = Field(default=0, ge=0)
    raw_context_tokens: int = Field(default=0, ge=0)
    compiled_context_tokens: int = Field(default=0, ge=0)
    llm_calls_count: int = Field(default=0, ge=0)
    estimated_usd: float = Field(default=0.0, ge=0.0)
    pricing_version: str = Field(min_length=1)
    token_source: TokenSource = TokenSource.TIKTOKEN
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def compiler_total_tokens(self) -> int:
        return self.compiler_input_tokens + self.compiler_output_tokens

    @computed_field  # type: ignore[prop-decorator]
    @property
    def agent_total_tokens(self) -> int:
        return self.agent_input_tokens + self.agent_output_tokens

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        """Exact end-to-end token total across embedding, compiler, and agent."""
        return (
            self.embed_tokens
            + self.compiler_input_tokens
            + self.compiler_output_tokens
            + self.agent_input_tokens
            + self.agent_output_tokens
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def prompt_compression_ratio(self) -> float:
        """Prompt-side compression fraction relative to raw context tokens."""
        if self.raw_context_tokens <= 0:
            return 0.0
        return round(1.0 - (self.compiled_context_tokens / self.raw_context_tokens), 6)

    def net_tokens_saved_vs_baseline(
        self,
        *,
        baseline_agent_input_tokens: int,
        baseline_agent_output_tokens: int = 0,
    ) -> int:
        """Return positive net tokens saved (or negative if overhead exceeded savings)."""
        baseline_total = baseline_agent_input_tokens + baseline_agent_output_tokens
        return baseline_total - self.total_tokens


class GateDecision(StrictModel):
    """Decision record emitted by CompilationGate before invoking a compiler LLM."""

    should_compile: bool
    effective_mode: CompilerMode
    bypass_reason: BypassReason = BypassReason.NONE
    raw_tokens: int = Field(ge=0)
    estimated_compiled_tokens: int = Field(ge=0)
    estimated_net_token_savings_ratio: float
    estimated_net_usd_savings_ratio: float
    expected_reuse_turns: int = Field(default=1, ge=1)
    rationale: str = Field(min_length=1)


class CompileRequest(StrictModel):
    """Strict input contract for context compilation requests."""

    corpus_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    mode: CompilerMode = CompilerMode.RETRIEVAL_SUMMARY
    summary_style: SummaryStyle = SummaryStyle.EXTRACTIVE
    output_format: OutputFormat = OutputFormat.STRUCTURED_BULLETS
    top_k: int = Field(default=5, ge=1, le=100)
    target_compiled_tokens: int = Field(default=250, ge=32, le=16000)
    nuance_sensitive: bool = False
    bypass_compiler: bool = False
    allow_lossy_on_nuance: bool = False
    expected_reuse_turns: int = Field(default=1, ge=1, le=100)
    agent_context_budget_tokens: int = Field(default=8192, ge=256)

    @model_validator(mode="after")
    def _validate_query(self) -> CompileRequest:
        if not self.query.strip():
            raise ValueError("query must not be blank")
        return self


class CompiledContext(StrictModel):
    """Compiled minimal context paired with verifiable provenance and token accounting."""

    compiled_context_id: str = Field(min_length=1)
    corpus_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    requested_mode: CompilerMode
    effective_mode: CompilerMode
    summary_style: SummaryStyle | None = None
    output_format: OutputFormat = OutputFormat.STRUCTURED_BULLETS
    bypass_reason: BypassReason = BypassReason.NONE
    fallback_triggered: bool = False
    compiled_text: str
    missing_information: list[str] = Field(default_factory=list)
    gate_decision: GateDecision
    provenance: ProvenanceManifest
    token_ledger: TokenLedger
    created_at: datetime = Field(default_factory=utc_now)


class AgentRunReceipt(StrictModel):
    """Auditable receipt binding an agent answer to its compiled context and source chunks."""

    run_id: str = Field(min_length=1)
    compiled_context_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    agent_model: str = Field(min_length=1)
    answer: str
    effective_mode: CompilerMode
    bypass_reason: BypassReason = BypassReason.NONE
    fallback_triggered: bool = False
    source_chunk_ids: list[str] = Field(default_factory=list)
    token_ledger: TokenLedger
    created_at: datetime = Field(default_factory=utc_now)

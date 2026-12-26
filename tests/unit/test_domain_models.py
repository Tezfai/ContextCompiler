"""Unit tests for strict Pydantic v2 domain models, provenance, and token accounting."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from context_compiler.config import PRICING_VERSION
from context_compiler.domain import (
    CHUNKER_VERSION,
    AgentRunReceipt,
    BypassReason,
    Chunk,
    CompiledContext,
    CompileRequest,
    CompilerMode,
    CorpusManifest,
    EmbeddingCompatibilityError,
    GateDecision,
    LatencyBreakdown,
    ProvenanceItem,
    ProvenanceManifest,
    SourceType,
    SummaryStyle,
    TokenLedger,
    TokenSource,
    compute_content_sha256,
    make_chunk_id,
)


def test_make_chunk_id_is_deterministic_and_sensitive_to_span_and_content() -> None:
    cid1 = make_chunk_id(
        source_uri="docs/policy.md",
        source_revision="v1",
        char_start=0,
        char_end=42,
        text="Renewal notice   requires 60 days.",
    )
    cid2 = make_chunk_id(
        source_uri="docs/policy.md",
        source_revision="v1",
        char_start=0,
        char_end=42,
        text="Renewal notice requires 60 days.",
    )
    cid_other_span = make_chunk_id(
        source_uri="docs/policy.md",
        source_revision="v1",
        char_start=1,
        char_end=42,
        text="Renewal notice requires 60 days.",
    )
    assert cid1 == cid2
    assert cid1.startswith("chk_")
    assert len(cid1) == 16
    assert cid1 != cid_other_span

    with pytest.raises(ValueError, match="char_start"):
        make_chunk_id(
            source_uri="docs/policy.md",
            source_revision="v1",
            char_start=10,
            char_end=10,
            text="invalid",
        )


def test_corpus_manifest_fail_closed_compatibility() -> None:
    manifest = CorpusManifest(
        corpus_id="corp_1",
        embedding_provider="hash",
        embedding_model="hash-ngram-256",
        embedding_dim=256,
        chunker_version=CHUNKER_VERSION,
    )
    manifest.assert_compatible(
        embedding_provider="hash",
        embedding_model="hash-ngram-256",
        embedding_dim=256,
        chunker_version=CHUNKER_VERSION,
    )

    with pytest.raises(EmbeddingCompatibilityError, match="embedding_model"):
        manifest.assert_compatible(
            embedding_provider="hash",
            embedding_model="other-model",
            embedding_dim=256,
        )

    with pytest.raises(EmbeddingCompatibilityError, match="embedding_dim"):
        manifest.assert_compatible(
            embedding_provider="hash",
            embedding_model="hash-ngram-256",
            embedding_dim=1536,
        )


def test_chunk_and_compile_request_enforce_strict_validation() -> None:
    cid = make_chunk_id(
        source_uri="doc://1",
        source_revision="v1",
        char_start=0,
        char_end=12,
        text="Hello world!",
    )
    chunk = Chunk(
        chunk_id=cid,
        document_id="doc_1",
        source_uri="doc://1",
        source_type=SourceType.TEXT,
        chunk_index=0,
        char_start=0,
        char_end=12,
        token_count=3,
        text="Hello world!",
    )
    assert chunk.chunk_id == cid
    assert len(compute_content_sha256("Hello world!")) == 64

    with pytest.raises(ValidationError):
        Chunk(
            chunk_id=cid,
            document_id="doc_1",
            source_uri="doc://1",
            source_type=SourceType.TEXT,
            chunk_index=0,
            char_start=12,
            char_end=12,
            token_count=3,
            text="Hello world!",
        )

    with pytest.raises(ValidationError):
        CompileRequest(corpus_id="corp_1", query="   ")

    with pytest.raises(ValidationError):
        CompileRequest(corpus_id="corp_1", query="What is X?", extra_field=True)  # type: ignore[call-arg]


def test_provenance_manifest_detects_and_requires_orphan_recording() -> None:
    item = ProvenanceItem(
        item_id="b1",
        statement="Notice period is 60 days.",
        source_chunk_ids=["chk_aaaaaaaaaaaa", "chk_aaaaaaaaaaaa"],
    )
    assert item.source_chunk_ids == ["chk_aaaaaaaaaaaa"]

    # Valid manifest: cited chunk is in candidate set
    valid = ProvenanceManifest(
        compiled_context_id="cc_1",
        candidate_chunk_ids=["chk_aaaaaaaaaaaa", "chk_bbbbbbbbbbbb"],
        used_chunk_ids=["chk_aaaaaaaaaaaa"],
        items=[item],
        grounding_score=1.0,
    )
    assert valid.has_orphan_citations is False

    # Unrecorded orphan citation must fail model validation
    with pytest.raises(ValidationError, match="Orphan chunk IDs"):
        ProvenanceManifest(
            compiled_context_id="cc_1",
            candidate_chunk_ids=["chk_bbbbbbbbbbbb"],
            used_chunk_ids=["chk_aaaaaaaaaaaa"],
            items=[item],
            grounding_score=0.0,
            orphan_chunk_ids=[],
        )

    # Explicitly recorded orphan citation sets has_orphan_citations=True
    flagged = ProvenanceManifest(
        compiled_context_id="cc_1",
        candidate_chunk_ids=["chk_bbbbbbbbbbbb"],
        used_chunk_ids=[],
        items=[item],
        grounding_score=0.0,
        orphan_chunk_ids=["chk_aaaaaaaaaaaa"],
        warnings=["Orphan chunk citation detected"],
    )
    assert flagged.has_orphan_citations is True


def test_token_ledger_true_end_to_end_accounting_and_round_trip() -> None:
    ledger = TokenLedger(
        embed_tokens=20,
        compiler_input_tokens=600,
        compiler_output_tokens=100,
        agent_input_tokens=150,
        agent_output_tokens=50,
        raw_context_tokens=1000,
        compiled_context_tokens=100,
        llm_calls_count=2,
        estimated_usd=0.0012,
        pricing_version=PRICING_VERSION,
        token_source=TokenSource.TIKTOKEN,
        latency_ms=LatencyBreakdown(
            retrieve_ms=5.5,
            compile_ms=120.25,
            verify_ms=1.25,
            agent_ms=210.0,
        ),
    )

    # True total tokens includes embed + compiler + agent
    assert ledger.compiler_total_tokens == 700
    assert ledger.agent_total_tokens == 200
    assert ledger.total_tokens == 920
    assert ledger.prompt_compression_ratio == pytest.approx(0.9)
    assert ledger.latency_ms.total_ms == pytest.approx(337.0)

    # Against a 1050-token full-context baseline (1000 input + 50 output), net savings is 130 tokens
    assert (
        ledger.net_tokens_saved_vs_baseline(
            baseline_agent_input_tokens=1000,
            baseline_agent_output_tokens=50,
        )
        == 130
    )
    # Against a tiny 500-token baseline, net savings is negative (-370 tokens) — exposing overhead!
    assert (
        ledger.net_tokens_saved_vs_baseline(
            baseline_agent_input_tokens=500,
            baseline_agent_output_tokens=50,
        )
        == -370
    )

    gate = GateDecision(
        should_compile=True,
        effective_mode=CompilerMode.RETRIEVAL_SUMMARY,
        bypass_reason=BypassReason.NONE,
        raw_tokens=1000,
        estimated_compiled_tokens=100,
        estimated_net_token_savings_ratio=0.18,
        estimated_net_usd_savings_ratio=0.65,
        expected_reuse_turns=1,
        rationale="Estimated USD savings exceed 15% threshold.",
    )
    provenance = ProvenanceManifest(
        compiled_context_id="cc_123",
        candidate_chunk_ids=["chk_0123456789ab"],
        used_chunk_ids=["chk_0123456789ab"],
        items=[
            ProvenanceItem(
                item_id="b1",
                statement="Key fact [chk_0123456789ab]",
                source_chunk_ids=["chk_0123456789ab"],
            )
        ],
        grounding_score=1.0,
    )
    compiled = CompiledContext(
        compiled_context_id="cc_123",
        corpus_id="corp_1",
        query="What is the key fact?",
        requested_mode=CompilerMode.RETRIEVAL_SUMMARY,
        effective_mode=CompilerMode.RETRIEVAL_SUMMARY,
        summary_style=SummaryStyle.EXTRACTIVE,
        compiled_text="- Key fact [chk_0123456789ab]",
        gate_decision=gate,
        provenance=provenance,
        token_ledger=ledger,
    )
    dumped = compiled.model_dump(mode="json")
    assert dumped["token_ledger"]["total_tokens"] == 920
    assert dumped["provenance"]["has_orphan_citations"] is False

    receipt = AgentRunReceipt(
        run_id="run_1",
        compiled_context_id=compiled.compiled_context_id,
        query=compiled.query,
        agent_model="scripted-agent-v1",
        answer="The key fact is X.",
        effective_mode=compiled.effective_mode,
        source_chunk_ids=compiled.provenance.used_chunk_ids,
        token_ledger=ledger,
    )
    assert receipt.source_chunk_ids == ["chk_0123456789ab"]

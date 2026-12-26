"""Offline unit tests for FAISSVectorStore, BM25Index, and HybridRetriever (RRF)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from context_compiler.domain import (
    CHUNKER_VERSION,
    Chunk,
    CorpusManifest,
    EmbeddingCompatibilityError,
    SourceType,
    make_chunk_id,
)
from context_compiler.embeddings import HashEmbeddingProvider
from context_compiler.ingestion import TokenAwareChunker, load_markdown
from context_compiler.retrieval import (
    BM25Index,
    FAISSVectorStore,
    HybridRetriever,
    fuse_reciprocal_rank,
)


def _make_chunk(text: str, *, idx: int, uri: str = "doc://test") -> Chunk:
    cid = make_chunk_id(
        source_uri=uri,
        source_revision="v1",
        char_start=idx * 100,
        char_end=idx * 100 + len(text),
        text=text,
    )
    return Chunk(
        chunk_id=cid,
        document_id="doc_1",
        source_uri=uri,
        source_type=SourceType.TEXT,
        chunk_index=idx,
        char_start=idx * 100,
        char_end=idx * 100 + len(text),
        token_count=max(1, len(text.split())),
        text=text,
    )


def test_faiss_vector_store_idempotency_tie_breaking_and_persistence(tmp_path: Path) -> None:
    manifest = CorpusManifest(
        corpus_id="corp_faiss",
        embedding_provider="hash",
        embedding_model="hash-ngram-16",
        embedding_dim=16,
        chunker_version=CHUNKER_VERSION,
    )
    store = FAISSVectorStore(manifest)

    c1 = _make_chunk("Alpha chunk identical vector", idx=0)
    c2 = _make_chunk("Beta chunk identical vector", idx=1)
    c3 = _make_chunk("Gamma orthogonal chunk", idx=2)

    same_vec = np.zeros(16, dtype=np.float32)
    same_vec[0] = 1.0
    ortho_vec = np.zeros(16, dtype=np.float32)
    ortho_vec[1] = 1.0
    vectors = np.stack([same_vec, same_vec, ortho_vec], axis=0)

    # First insert adds 3 chunks; duplicate insert adds 0 (idempotent)
    assert store.add_chunks([c1, c2, c3], vectors) == 3
    assert store.add_chunks([c1, c2, c3], vectors) == 0
    assert store.size == 3

    # Exact score tie between c1 and c2 MUST break deterministically by chunk_id
    hits = store.search(same_vec, top_k=2)
    assert len(hits) == 2
    expected_tie_order = sorted([c1.chunk_id, c2.chunk_id])
    assert [h.chunk.chunk_id for h in hits] == expected_tie_order

    # Dimension mismatch fails closed
    with pytest.raises(EmbeddingCompatibilityError):
        store.search(np.zeros(8, dtype=np.float32), top_k=1)

    # Save & load round-trip
    index_dir = tmp_path / "corp_faiss"
    store.save(index_dir)

    reloaded = FAISSVectorStore.load(
        index_dir,
        expected_embedding_provider="hash",
        expected_embedding_model="hash-ngram-16",
        expected_embedding_dim=16,
        expected_chunker_version=CHUNKER_VERSION,
    )
    assert reloaded.size == 3
    reloaded_hits = reloaded.search(same_vec, top_k=2)
    assert [h.chunk.chunk_id for h in reloaded_hits] == expected_tie_order

    # Loading with mismatched model / dim / chunker fails closed
    with pytest.raises(EmbeddingCompatibilityError, match="embedding_model"):
        FAISSVectorStore.load(
            index_dir,
            expected_embedding_provider="hash",
            expected_embedding_model="different-model",
            expected_embedding_dim=16,
        )
    with pytest.raises(EmbeddingCompatibilityError, match="embedding_dim"):
        FAISSVectorStore.load(
            index_dir,
            expected_embedding_provider="hash",
            expected_embedding_model="hash-ngram-16",
            expected_embedding_dim=32,
        )
    with pytest.raises(EmbeddingCompatibilityError, match="chunker_version"):
        FAISSVectorStore.load(
            index_dir,
            expected_embedding_provider="hash",
            expected_embedding_model="hash-ngram-16",
            expected_embedding_dim=16,
            expected_chunker_version="chunker-v2",
        )

    # Corrupted chunks file (count mismatch vs FAISS index) fails closed
    (index_dir / "chunks.jsonl").write_text(c1.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(EmbeddingCompatibilityError, match="vector count"):
        FAISSVectorStore.load(
            index_dir,
            expected_embedding_provider="hash",
            expected_embedding_model="hash-ngram-16",
            expected_embedding_dim=16,
        )


def test_bm25_exact_identifier_lookup_and_rrf_fusion() -> None:
    c_exact = _make_chunk("Order SKU99421 shipped via cold-chain freight on May 4.", idx=0)
    c_general = _make_chunk("Standard freight shipments leave the warehouse daily.", idx=1)
    c_noise = _make_chunk("Quarterly marketing review deck for European regions.", idx=2)

    bm25 = BM25Index()
    assert bm25.add_chunks([c_exact, c_general, c_noise]) == 3
    assert bm25.add_chunks([c_exact]) == 0

    hits = bm25.search("SKU99421 cold-chain", top_k=2)
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == c_exact.chunk_id
    assert hits[0].retrieval_method == "bm25"

    assert bm25.search("nonexistenttermxyz", top_k=2) == []

    # RRF prefers a chunk ranked well in BOTH lists over a chunk appearing in only one
    fused = fuse_reciprocal_rank(
        [
            [
                hits[0].model_copy(update={"chunk": c_general, "rank": 1}),
                hits[0].model_copy(update={"chunk": c_exact, "rank": 2}),
            ],
            [
                hits[0].model_copy(update={"chunk": c_exact, "rank": 1}),
                hits[0].model_copy(update={"chunk": c_noise, "rank": 2}),
            ],
        ],
        rrf_k=60,
        top_k=3,
    )
    assert fused[0].chunk.chunk_id == c_exact.chunk_id
    assert fused[0].retrieval_method == "hybrid_rrf"


def test_hybrid_retriever_end_to_end_idempotency_and_fail_closed_mismatch() -> None:
    md = (
        "# Vector Store\n\n"
        "ContextCompiler uses local FAISS IndexFlatIP with cosine similarity "
        "over L2-normalized vectors.\n\n"
        "# Provenance\n\n"
        "Every summary bullet must reference valid chunk_id values "
        "from the retrieved candidate set.\n\n"
        "# Billing\n\n"
        "The cost gate skips compilation whenever net savings fall below "
        "the 15 percent threshold.\n"
    )
    loaded = load_markdown(md, source_uri="docs/architecture.md")
    chunker = TokenAwareChunker(chunk_size_tokens=64, chunk_overlap_tokens=16)
    _, chunks = chunker.chunk_source(loaded, corpus_id="corp_arch")

    embedder = HashEmbeddingProvider(dim=256, model_name="hash-ngram-256")
    manifest = CorpusManifest(
        corpus_id="corp_arch",
        embedding_provider=embedder.provider_name,
        embedding_model=embedder.model_name,
        embedding_dim=embedder.embedding_dim,
        chunker_version=chunker.chunker_version,
    )
    store = FAISSVectorStore(manifest)
    retriever = HybridRetriever(
        vector_store=store,
        embedding_provider=embedder,
        hybrid_enabled=True,
    )

    first_ingest = retriever.ingest_chunks(chunks)
    assert first_ingest.added_count == len(chunks)
    assert first_ingest.skipped_count == 0
    assert first_ingest.embed_tokens > 0

    # Re-ingesting identical chunks skips embedding completely (0 wasted tokens)
    second_ingest = retriever.ingest_chunks(chunks)
    assert second_ingest.added_count == 0
    assert second_ingest.skipped_count == len(chunks)
    assert second_ingest.embed_tokens == 0

    res1 = retriever.retrieve("FAISS IndexFlatIP cosine similarity", top_k=2)
    res2 = retriever.retrieve("FAISS IndexFlatIP cosine similarity", top_k=2)
    assert res1.retrieval_method == "hybrid_rrf"
    assert res1.embed_tokens > 0
    assert [c.chunk.chunk_id for c in res1.chunks] == [c.chunk.chunk_id for c in res2.chunks]
    assert "FAISS IndexFlatIP" in res1.chunks[0].chunk.text

    # Dense-only mode works deterministically too
    dense_only = HybridRetriever(
        vector_store=store,
        embedding_provider=embedder,
        hybrid_enabled=False,
    )
    dense_res = dense_only.retrieve("chunk_id retrieved candidate set", top_k=1)
    assert dense_res.retrieval_method == "faiss_cosine"
    assert "chunk_id" in dense_res.chunks[0].chunk.text

    # Mismatched embedder fails closed immediately
    wrong_embedder = HashEmbeddingProvider(dim=128, model_name="hash-ngram-128")
    with pytest.raises(EmbeddingCompatibilityError):
        HybridRetriever(vector_store=store, embedding_provider=wrong_embedder)

"""Fail-closed dense FAISS and BM25 Reciprocal Rank Fusion (RRF) hybrid retriever."""

from __future__ import annotations

import time
from collections.abc import Sequence

from context_compiler.domain import CHUNKER_VERSION, Chunk, RetrievedChunk
from context_compiler.embeddings.base import EmbeddingProvider
from context_compiler.retrieval.base import (
    IngestChunksResult,
    RetrievalResult,
    VectorStore,
)
from context_compiler.retrieval.bm25 import BM25Index


def fuse_reciprocal_rank(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    rrf_k: int = 60,
    top_k: int,
) -> list[RetrievedChunk]:
    """Combine multiple ranked chunk lists using Reciprocal Rank Fusion (RRF)."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    fused_scores: dict[str, float] = {}
    chunk_by_id: dict[str, Chunk] = {}

    for ranked in ranked_lists:
        for item in ranked:
            cid = item.chunk.chunk_id
            chunk_by_id[cid] = item.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rrf_k + item.rank))

    ordered = sorted(
        fused_scores.items(),
        key=lambda pair: (-round(pair[1], 10), pair[0]),
    )
    return [
        RetrievedChunk(
            chunk=chunk_by_id[cid],
            rank=rank,
            score=round(score, 8),
            retrieval_method="hybrid_rrf",
        )
        for rank, (cid, score) in enumerate(ordered[:top_k], start=1)
    ]


class HybridRetriever:
    """Orchestrates fail-closed manifest checks, FAISS search, and optional BM25 RRF fusion."""

    def __init__(
        self,
        *,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
        bm25_index: BM25Index | None = None,
        hybrid_enabled: bool = True,
        rrf_k: int = 60,
        chunker_version: str = CHUNKER_VERSION,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        self._vector_store = vector_store
        self._embedder = embedding_provider
        self._hybrid_enabled = hybrid_enabled
        self._rrf_k = rrf_k
        self._chunker_version = chunker_version

        self._assert_compatible()

        self._bm25: BM25Index | None
        if hybrid_enabled:
            self._bm25 = bm25_index if bm25_index is not None else BM25Index()
            existing = vector_store.all_chunks()
            if existing:
                self._bm25.add_chunks(existing)
        else:
            self._bm25 = bm25_index

    @property
    def vector_store(self) -> VectorStore:
        return self._vector_store

    @property
    def embedding_provider(self) -> EmbeddingProvider:
        return self._embedder

    @property
    def hybrid_enabled(self) -> bool:
        return self._hybrid_enabled

    def _assert_compatible(self) -> None:
        self._vector_store.manifest.assert_compatible(
            embedding_provider=self._embedder.provider_name,
            embedding_model=self._embedder.model_name,
            embedding_dim=self._embedder.embedding_dim,
            chunker_version=self._chunker_version,
        )

    def ingest_chunks(self, chunks: Sequence[Chunk]) -> IngestChunksResult:
        """Embed and index only unseen chunks so re-ingestion stays idempotent and zero-waste."""
        self._assert_compatible()
        if not chunks:
            empty_batch = self._embedder.embed_texts([])
            return IngestChunksResult(
                added_count=0,
                skipped_count=0,
                embed_tokens=0,
                token_source=empty_batch.token_source,
            )

        unseen: list[Chunk] = []
        seen_batch: set[str] = set()
        skipped = 0
        for chunk in chunks:
            if (
                self._vector_store.get_chunk(chunk.chunk_id) is not None
                or chunk.chunk_id in seen_batch
            ):
                skipped += 1
                continue
            seen_batch.add(chunk.chunk_id)
            unseen.append(chunk)

        if not unseen:
            empty_batch = self._embedder.embed_texts([])
            return IngestChunksResult(
                added_count=0,
                skipped_count=skipped,
                embed_tokens=0,
                token_source=empty_batch.token_source,
            )

        batch = self._embedder.embed_texts([chunk.text for chunk in unseen])
        added = self._vector_store.add_chunks(unseen, batch.vectors)
        if self._bm25 is not None:
            self._bm25.add_chunks(unseen)

        return IngestChunksResult(
            added_count=added,
            skipped_count=skipped,
            embed_tokens=batch.embed_tokens,
            token_source=batch.token_source,
        )

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Retrieve top-K chunks via dense FAISS cosine or FAISS + BM25 RRF hybrid scoring."""
        if not query.strip():
            raise ValueError("query must not be blank")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        self._assert_compatible()
        t0 = time.perf_counter()

        query_batch = self._embedder.embed_query(query)
        if self._vector_store.size == 0:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return RetrievalResult(
                chunks=[],
                embed_tokens=query_batch.embed_tokens,
                token_source=query_batch.token_source,
                retrieve_ms=elapsed_ms,
                retrieval_method="hybrid_rrf" if self._hybrid_enabled else "faiss_cosine",
            )

        if not self._hybrid_enabled or self._bm25 is None:
            dense_hits = self._vector_store.search(query_batch.vectors, top_k=top_k)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return RetrievalResult(
                chunks=dense_hits,
                embed_tokens=query_batch.embed_tokens,
                token_source=query_batch.token_source,
                retrieve_ms=elapsed_ms,
                retrieval_method="faiss_cosine",
            )

        pool_k = min(self._vector_store.size, max(top_k * 3, 20))
        dense_hits = self._vector_store.search(query_batch.vectors, top_k=pool_k)
        lexical_hits = self._bm25.search(query, top_k=pool_k)
        fused = fuse_reciprocal_rank(
            [dense_hits, lexical_hits],
            rrf_k=self._rrf_k,
            top_k=top_k,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RetrievalResult(
            chunks=fused,
            embed_tokens=query_batch.embed_tokens,
            token_source=query_batch.token_source,
            retrieve_ms=elapsed_ms,
            retrieval_method="hybrid_rrf",
        )

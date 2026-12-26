"""Fail-closed FAISS IndexFlatIP vector store with deterministic ordering and persistence."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np
from numpy.typing import NDArray

from context_compiler.domain import (
    CHUNKER_VERSION,
    Chunk,
    CorpusManifest,
    EmbeddingCompatibilityError,
    RetrievedChunk,
)
from context_compiler.embeddings.base import l2_normalize_rows

_MANIFEST_FILENAME = "manifest.json"
_CHUNKS_FILENAME = "chunks.jsonl"
_INDEX_FILENAME = "index.faiss"


class FAISSVectorStore:
    """Exact cosine similarity local FAISS store pinned to an immutable CorpusManifest."""

    def __init__(self, manifest: CorpusManifest) -> None:
        self._manifest = manifest
        self._index: faiss.Index = faiss.IndexFlatIP(manifest.embedding_dim)
        self._chunks: list[Chunk] = []
        self._chunk_lookup: dict[str, Chunk] = {}

    @property
    def manifest(self) -> CorpusManifest:
        return self._manifest

    @property
    def size(self) -> int:
        return len(self._chunks)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunk_lookup.get(chunk_id)

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def add_chunks(self, chunks: Sequence[Chunk], vectors: NDArray[np.float32]) -> int:
        """Idempotently add unique chunks and L2-normalized vectors to the FAISS index."""
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise EmbeddingCompatibilityError(
                f"Expected 2D vector matrix for corpus {self._manifest.corpus_id!r}, "
                f"got shape {arr.shape}."
            )
        if arr.shape[0] != len(chunks):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match vector rows ({arr.shape[0]})."
            )
        if arr.shape[1] != self._manifest.embedding_dim:
            raise EmbeddingCompatibilityError(
                f"Vector dimension {arr.shape[1]} does not match corpus "
                f"{self._manifest.corpus_id!r} manifest dimension {self._manifest.embedding_dim}."
            )
        if len(chunks) == 0:
            return 0

        normalized = l2_normalize_rows(arr)

        new_chunks: list[Chunk] = []
        new_rows: list[int] = []
        seen_in_batch: set[str] = set()
        for row_idx, chunk in enumerate(chunks):
            if chunk.chunk_id in self._chunk_lookup or chunk.chunk_id in seen_in_batch:
                continue
            seen_in_batch.add(chunk.chunk_id)
            new_chunks.append(chunk)
            new_rows.append(row_idx)

        if not new_chunks:
            return 0

        selected = np.ascontiguousarray(normalized[new_rows], dtype=np.float32)
        self._index.add(selected)
        for chunk in new_chunks:
            self._chunks.append(chunk)
            self._chunk_lookup[chunk.chunk_id] = chunk
        return len(new_chunks)

    def search(self, query_vector: NDArray[np.float32], *, top_k: int) -> list[RetrievedChunk]:
        """Run exact cosine similarity search with deterministic (-score, chunk_id) ordering."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        q = np.asarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.ndim != 2 or q.shape[0] != 1:
            raise ValueError(f"Expected single query vector of shape (1, D) or (D,), got {q.shape}")
        if q.shape[1] != self._manifest.embedding_dim:
            raise EmbeddingCompatibilityError(
                f"Query vector dimension {q.shape[1]} does not match corpus "
                f"{self._manifest.corpus_id!r} manifest dimension {self._manifest.embedding_dim}."
            )
        if self.size == 0:
            return []

        q_norm = l2_normalize_rows(q)
        # Fetch full corpus when small or a padded candidate pool so score ties break
        # deterministically by chunk_id across runs.
        fetch_k = self.size if self.size <= 256 else min(self.size, max(top_k * 4, top_k + 32))
        scores, indices = self._index.search(q_norm, fetch_k)

        candidates: list[tuple[float, Chunk]] = []
        for raw_score, row_id in zip(scores[0], indices[0], strict=True):
            idx = int(row_id)
            if idx < 0 or idx >= len(self._chunks):
                continue
            candidates.append((float(raw_score), self._chunks[idx]))

        candidates.sort(key=lambda pair: (-round(pair[0], 7), pair[1].chunk_id))
        top_candidates = candidates[:top_k]
        return [
            RetrievedChunk(
                chunk=chunk,
                rank=rank,
                score=round(score, 8),
                retrieval_method="faiss_cosine",
            )
            for rank, (score, chunk) in enumerate(top_candidates, start=1)
        ]

    def save(self, directory: Path) -> None:
        """Persist FAISS index, pinned CorpusManifest, and ordered chunks to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        manifest_path = directory / _MANIFEST_FILENAME
        chunks_path = directory / _CHUNKS_FILENAME
        index_path = directory / _INDEX_FILENAME

        manifest_path.write_text(
            self._manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        with chunks_path.open("w", encoding="utf-8") as handle:
            for chunk in self._chunks:
                handle.write(chunk.model_dump_json() + "\n")
        faiss.write_index(self._index, str(index_path))

    @classmethod
    def load(
        cls,
        directory: Path,
        *,
        expected_embedding_provider: str,
        expected_embedding_model: str,
        expected_embedding_dim: int,
        expected_chunker_version: str = CHUNKER_VERSION,
    ) -> FAISSVectorStore:
        """Load a persisted FAISS corpus and fail closed on any manifest or integrity mismatch."""
        manifest_path = directory / _MANIFEST_FILENAME
        chunks_path = directory / _CHUNKS_FILENAME
        index_path = directory / _INDEX_FILENAME

        for required in (manifest_path, chunks_path, index_path):
            if not required.is_file():
                raise EmbeddingCompatibilityError(
                    f"Persisted FAISS corpus directory {directory} is missing {required.name}."
                )

        try:
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = CorpusManifest.model_validate(raw_manifest)
        except Exception as exc:
            raise EmbeddingCompatibilityError(
                f"Failed to parse corpus manifest in {manifest_path}: {exc}"
            ) from exc

        manifest.assert_compatible(
            embedding_provider=expected_embedding_provider,
            embedding_model=expected_embedding_model,
            embedding_dim=expected_embedding_dim,
            chunker_version=expected_chunker_version,
        )

        chunks: list[Chunk] = []
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    chunks.append(Chunk.model_validate_json(stripped))
                except Exception as exc:
                    raise EmbeddingCompatibilityError(
                        f"Invalid chunk record on line {line_no} of {chunks_path}: {exc}"
                    ) from exc

        index = faiss.read_index(str(index_path))
        if int(index.d) != manifest.embedding_dim:
            raise EmbeddingCompatibilityError(
                f"Persisted FAISS index dimension ({index.d}) mismatches manifest "
                f"dimension ({manifest.embedding_dim})."
            )
        if int(index.ntotal) != len(chunks):
            raise EmbeddingCompatibilityError(
                f"Persisted FAISS vector count ({index.ntotal}) mismatches chunk count "
                f"({len(chunks)})."
            )

        store = cls(manifest)
        store._index = index
        store._chunks = chunks
        store._chunk_lookup = {chunk.chunk_id: chunk for chunk in chunks}
        return store

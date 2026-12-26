"""Pure-Python deterministic Okapi BM25 lexical index for hybrid RRF retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from context_compiler.domain import Chunk, RetrievedChunk

_LEXICAL_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize_lexical(text: str) -> list[str]:
    return _LEXICAL_TOKEN_RE.findall(text.lower())


class BM25Index:
    """Deterministic in-memory Okapi BM25 index with idempotent chunk ingestion."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0.0:
            raise ValueError("k1 must be >= 0.0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0.0, 1.0]")
        self._k1 = k1
        self._b = b
        self._chunks: list[Chunk] = []
        self._chunk_ids: set[str] = set()
        self._term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_freq: Counter[str] = Counter()
        self._total_doc_len: int = 0

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: Sequence[Chunk]) -> int:
        """Add unique chunks incrementally to the BM25 statistics."""
        added = 0
        for chunk in chunks:
            if chunk.chunk_id in self._chunk_ids:
                continue
            tokens = _tokenize_lexical(chunk.text)
            tf = Counter(tokens)
            self._chunks.append(chunk)
            self._chunk_ids.add(chunk.chunk_id)
            self._term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            self._total_doc_len += len(tokens)
            for term in tf:
                self._doc_freq[term] += 1
            added += 1
        return added

    def search(self, query: str, *, top_k: int) -> list[RetrievedChunk]:
        """Rank chunks by Okapi BM25 score with deterministic (-score, chunk_id) tie-breaking."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.size == 0:
            return []

        query_terms = _tokenize_lexical(query)
        if not query_terms:
            return []

        n_docs = len(self._chunks)
        avgdl = self._total_doc_len / n_docs if n_docs > 0 else 0.0
        if avgdl <= 0.0:
            return []

        unique_query_terms = dict.fromkeys(query_terms)
        scored: list[tuple[float, Chunk]] = []
        for idx, chunk in enumerate(self._chunks):
            tf_map = self._term_freqs[idx]
            doc_len = self._doc_lengths[idx]
            score = 0.0
            for term in unique_query_terms:
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                df = self._doc_freq[term]
                # Non-negative BM25+ IDF keeps positive signal on small corpora
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self._k1 * (1.0 - self._b + self._b * (doc_len / avgdl))
                score += idf * (tf * (self._k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda pair: (-round(pair[0], 7), pair[1].chunk_id))
        return [
            RetrievedChunk(
                chunk=chunk,
                rank=rank,
                score=round(score, 8),
                retrieval_method="bm25",
            )
            for rank, (score, chunk) in enumerate(scored[:top_k], start=1)
        ]

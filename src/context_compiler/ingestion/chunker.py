"""Structure-aware, token-measured chunker with deterministic content-addressed chunk IDs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from context_compiler.domain import (
    CHUNKER_VERSION,
    Chunk,
    Document,
    SourceType,
    make_chunk_id,
)
from context_compiler.ingestion.loaders import LoadedSource, SourceSegment
from context_compiler.tokenization import TokenCounter

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_SPAN_RE = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class _AtomicUnit:
    char_start: int
    char_end: int
    text: str
    token_count: int
    metadata: dict[str, Any]


def make_document_id(
    *,
    corpus_id: str,
    source_uri: str,
    source_revision: str,
    content_sha256: str,
) -> str:
    """Generate a deterministic document ID scoped to corpus, URI, revision, and content."""
    payload = f"{corpus_id}|{source_uri}|{source_revision}|{content_sha256}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"doc_{digest[:12]}"


class TokenAwareChunker:
    """Split LoadedSource into token-bounded chunks preserving exact document spans."""

    def __init__(
        self,
        *,
        token_counter: TokenCounter | None = None,
        chunk_size_tokens: int = 384,
        chunk_overlap_tokens: int = 64,
        chunker_version: str = CHUNKER_VERSION,
    ) -> None:
        if chunk_size_tokens < 16:
            raise ValueError("chunk_size_tokens must be >= 16")
        if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must satisfy 0 <= overlap < chunk_size_tokens")
        self._counter = token_counter or TokenCounter()
        self._chunk_size = chunk_size_tokens
        self._chunk_overlap = chunk_overlap_tokens
        self._chunker_version = chunker_version

    @property
    def chunker_version(self) -> str:
        return self._chunker_version

    @property
    def chunk_size_tokens(self) -> int:
        return self._chunk_size

    @property
    def chunk_overlap_tokens(self) -> int:
        return self._chunk_overlap

    def chunk_source(
        self,
        loaded: LoadedSource,
        *,
        corpus_id: str,
        document_id: str | None = None,
    ) -> tuple[Document, list[Chunk]]:
        """Chunk a LoadedSource deterministically and return its Document + Chunk list."""
        resolved_doc_id = document_id or make_document_id(
            corpus_id=corpus_id,
            source_uri=loaded.source_uri,
            source_revision=loaded.source_revision,
            content_sha256=loaded.content_sha256,
        )
        raw_token_count = self._counter.count_tokens(loaded.full_text)
        document = Document(
            document_id=resolved_doc_id,
            corpus_id=corpus_id,
            source_uri=loaded.source_uri,
            source_type=loaded.source_type,
            source_revision=loaded.source_revision,
            content_sha256=loaded.content_sha256,
            raw_token_count=raw_token_count,
            metadata=dict(loaded.metadata),
        )

        units = self._build_atomic_units(loaded)
        grouped = self._pack_units(
            units, full_text=loaded.full_text, source_type=loaded.source_type
        )

        chunks: list[Chunk] = []
        for idx, group in enumerate(grouped):
            char_start = group[0].char_start
            char_end = group[-1].char_end
            chunk_text = loaded.full_text[char_start:char_end]
            token_count = max(1, self._counter.count_tokens(chunk_text))
            chunk_id = make_chunk_id(
                source_uri=loaded.source_uri,
                source_revision=loaded.source_revision,
                char_start=char_start,
                char_end=char_end,
                text=chunk_text,
            )
            chunk_meta = self._merge_metadata(group, loaded.source_type)
            chunk_meta["chunker_version"] = self._chunker_version
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=resolved_doc_id,
                    source_uri=loaded.source_uri,
                    source_type=loaded.source_type,
                    chunk_index=idx,
                    char_start=char_start,
                    char_end=char_end,
                    token_count=token_count,
                    text=chunk_text,
                    metadata=chunk_meta,
                )
            )
        return document, chunks

    def _build_atomic_units(self, loaded: LoadedSource) -> list[_AtomicUnit]:
        units: list[_AtomicUnit] = []
        for seg in loaded.segments:
            seg_tokens = self._counter.count_tokens(seg.text)
            if seg_tokens <= self._chunk_size:
                units.append(
                    _AtomicUnit(
                        char_start=seg.char_start,
                        char_end=seg.char_end,
                        text=seg.text,
                        token_count=max(1, seg_tokens),
                        metadata=dict(seg.metadata),
                    )
                )
            else:
                units.extend(self._split_oversized_segment(seg))
        return units

    def _split_oversized_segment(self, seg: SourceSegment) -> list[_AtomicUnit]:
        """Split an oversized segment by sentence boundaries, then token-bounded word slices."""
        sentences: list[tuple[int, int, str]] = []
        cursor = 0
        for match in _SENTENCE_BOUNDARY_RE.finditer(seg.text):
            piece = seg.text[cursor : match.start()]
            if piece.strip():
                lead = len(piece) - len(piece.lstrip())
                trimmed = piece.strip()
                start = seg.char_start + cursor + lead
                sentences.append((start, start + len(trimmed), trimmed))
            cursor = match.end()
        tail = seg.text[cursor:]
        if tail.strip():
            lead = len(tail) - len(tail.lstrip())
            trimmed = tail.strip()
            start = seg.char_start + cursor + lead
            sentences.append((start, start + len(trimmed), trimmed))

        units: list[_AtomicUnit] = []
        for start, end, sent_text in sentences:
            tokens = self._counter.count_tokens(sent_text)
            if tokens <= self._chunk_size:
                units.append(
                    _AtomicUnit(
                        char_start=start,
                        char_end=end,
                        text=sent_text,
                        token_count=max(1, tokens),
                        metadata=dict(seg.metadata),
                    )
                )
            else:
                units.extend(self._split_by_words(sent_text, base_offset=start, meta=seg.metadata))
        return units

    def _split_by_words(
        self,
        text: str,
        *,
        base_offset: int,
        meta: dict[str, Any],
    ) -> list[_AtomicUnit]:
        """Fallback word/character slicer guaranteeing every atomic unit <= chunk_size_tokens."""
        word_matches = list(_WORD_SPAN_RE.finditer(text))
        if not word_matches:
            return []

        units: list[_AtomicUnit] = []
        idx = 0
        while idx < len(word_matches):
            start_pos = word_matches[idx].start()
            end_idx = idx
            while end_idx < len(word_matches):
                candidate = text[start_pos : word_matches[end_idx].end()]
                if self._counter.count_tokens(candidate) <= self._chunk_size:
                    end_idx += 1
                else:
                    break

            if end_idx == idx:
                # Single ultra-long unspaced token: slice by exact token count.
                single_word = word_matches[idx].group(0)
                sub_cursor = 0
                while sub_cursor < len(single_word):
                    piece = self._counter.truncate_to_tokens(
                        single_word[sub_cursor:], self._chunk_size
                    )
                    if not piece:
                        piece = single_word[sub_cursor : sub_cursor + 1]
                    piece_start = base_offset + start_pos + sub_cursor
                    units.append(
                        _AtomicUnit(
                            char_start=piece_start,
                            char_end=piece_start + len(piece),
                            text=piece,
                            token_count=max(1, self._counter.count_tokens(piece)),
                            metadata=dict(meta),
                        )
                    )
                    sub_cursor += len(piece)
                idx += 1
            else:
                slice_end = word_matches[end_idx - 1].end()
                slice_text = text[start_pos:slice_end]
                units.append(
                    _AtomicUnit(
                        char_start=base_offset + start_pos,
                        char_end=base_offset + slice_end,
                        text=slice_text,
                        token_count=max(1, self._counter.count_tokens(slice_text)),
                        metadata=dict(meta),
                    )
                )
                idx = end_idx

        return units

    def _pack_units(
        self,
        units: list[_AtomicUnit],
        *,
        full_text: str,
        source_type: SourceType,
    ) -> list[list[_AtomicUnit]]:
        """Pack atomic units into token-bounded chunks with structure-aware overlap."""
        if not units:
            return []

        groups: list[list[_AtomicUnit]] = []
        current: list[_AtomicUnit] = []

        for unit in units:
            if not current:
                current.append(unit)
                continue

            # Start a fresh chunk at explicit heading boundaries so sections stay cleanly scoped,
            # unless the current buffer contains only a heading itself.
            if (
                source_type in {SourceType.MARKDOWN, SourceType.HTML}
                and unit.metadata.get("is_heading") is True
                and not all(u.metadata.get("is_heading") is True for u in current)
            ):
                groups.append(current)
                current = [unit]
                continue

            candidate_text = full_text[current[0].char_start : unit.char_end]
            candidate_tokens = self._counter.count_tokens(candidate_text)
            if candidate_tokens <= self._chunk_size:
                current.append(unit)
                continue

            groups.append(current)
            overlap_units = self._select_overlap(current, next_unit=unit, full_text=full_text)
            current = [*overlap_units, unit]

        if current:
            groups.append(current)
        return groups

    def _select_overlap(
        self,
        previous: list[_AtomicUnit],
        *,
        next_unit: _AtomicUnit,
        full_text: str,
    ) -> list[_AtomicUnit]:
        """Select trailing atomic units from previous chunk fitting within overlap + next_unit."""
        if self._chunk_overlap <= 0 or len(previous) <= 1:
            return []

        selected: list[_AtomicUnit] = []
        for unit in reversed(previous[1:]):
            # Avoid carrying a heading from a different section into the next section.
            if (
                unit.metadata.get("section_title") != next_unit.metadata.get("section_title")
                and next_unit.metadata.get("section_title") is not None
            ):
                break
            candidate_overlap = [unit, *selected]
            overlap_text = full_text[
                candidate_overlap[0].char_start : candidate_overlap[-1].char_end
            ]
            if self._counter.count_tokens(overlap_text) > self._chunk_overlap:
                break
            combined_text = full_text[candidate_overlap[0].char_start : next_unit.char_end]
            if self._counter.count_tokens(combined_text) > self._chunk_size:
                break
            selected = candidate_overlap
        return selected

    @staticmethod
    def _merge_metadata(units: list[_AtomicUnit], source_type: SourceType) -> dict[str, Any]:
        """Consolidate section, page, speaker, and turn metadata across packed units."""
        merged: dict[str, Any] = {}

        sections = list(
            dict.fromkeys(
                str(u.metadata["section_title"])
                for u in units
                if u.metadata.get("section_title") is not None
            )
        )
        if sections:
            merged["section_title"] = sections[0]
            if len(sections) > 1:
                merged["section_titles"] = sections

        pages = list(
            dict.fromkeys(
                int(u.metadata["page_number"])
                for u in units
                if u.metadata.get("page_number") is not None
            )
        )
        if pages:
            merged["page_number"] = pages[0]
            if len(pages) > 1:
                merged["page_numbers"] = pages

        if source_type == SourceType.CONVERSATION:
            turn_indices = list(
                dict.fromkeys(
                    int(u.metadata["turn_index"])
                    for u in units
                    if u.metadata.get("turn_index") is not None
                )
            )
            speakers = list(
                dict.fromkeys(
                    str(u.metadata["speaker"])
                    for u in units
                    if u.metadata.get("speaker") is not None
                )
            )
            if turn_indices:
                merged["turn_indices"] = turn_indices
                merged["start_turn"] = turn_indices[0]
                merged["end_turn"] = turn_indices[-1]
            if speakers:
                merged["speakers"] = speakers

        return merged

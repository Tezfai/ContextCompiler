"""Document and conversation ingestion loaders preserving exact character spans."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from pydantic import Field, ValidationError
from pypdf import PdfReader

from context_compiler.domain import (
    IngestionError,
    SourceType,
    StrictModel,
    compute_content_sha256,
)

_PARAGRAPH_SPLIT_RE = re.compile(r"\n[ \t]*\n+")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_HTML_BLOCK_TAGS = (
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "li",
    "pre",
    "blockquote",
)


class ConversationTurn(StrictModel):
    """Normalized turn in a multi-turn conversation history log."""

    role: str = Field(min_length=1)
    content: str = Field(min_length=1)
    turn_index: int = Field(ge=0)
    timestamp: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceSegment(StrictModel):
    """Logical source unit with exact character offsets in the normalized document text."""

    text: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class LoadedSource(StrictModel):
    """Normalized source document ready for token-aware structure-preserving chunking."""

    source_uri: str = Field(min_length=1)
    source_type: SourceType
    source_revision: str = Field(default="v1", min_length=1)
    full_text: str = Field(min_length=1)
    content_sha256: str = Field(min_length=64, max_length=64)
    segments: list[SourceSegment] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _extract_paragraph_spans(
    text: str,
    *,
    base_offset: int = 0,
    base_metadata: Mapping[str, Any] | None = None,
) -> list[SourceSegment]:
    """Split text into non-blank paragraphs while preserving exact char offsets."""
    segments: list[SourceSegment] = []
    meta = dict(base_metadata) if base_metadata else {}
    cursor = 0
    for match in _PARAGRAPH_SPLIT_RE.finditer(text):
        raw_piece = text[cursor : match.start()]
        _append_trimmed_segment(
            segments,
            raw_piece,
            piece_start=base_offset + cursor,
            metadata=meta,
        )
        cursor = match.end()
    _append_trimmed_segment(
        segments,
        text[cursor:],
        piece_start=base_offset + cursor,
        metadata=meta,
    )
    return segments


def _append_trimmed_segment(
    segments: list[SourceSegment],
    raw_piece: str,
    *,
    piece_start: int,
    metadata: Mapping[str, Any],
) -> None:
    stripped = raw_piece.strip()
    if not stripped:
        return
    leading_ws = len(raw_piece) - len(raw_piece.lstrip())
    char_start = piece_start + leading_ws
    char_end = char_start + len(stripped)
    segments.append(
        SourceSegment(
            text=stripped,
            char_start=char_start,
            char_end=char_end,
            metadata=dict(metadata),
        )
    )


def load_text(
    text: str,
    *,
    source_uri: str,
    source_revision: str = "v1",
    metadata: Mapping[str, Any] | None = None,
) -> LoadedSource:
    """Load plain text into paragraph segments with exact character spans."""
    normalized = _normalize_newlines(text)
    segments = _extract_paragraph_spans(normalized)
    if not segments:
        raise IngestionError(f"Plain text source {source_uri!r} contains no non-blank content.")
    return LoadedSource(
        source_uri=source_uri,
        source_type=SourceType.TEXT,
        source_revision=source_revision,
        full_text=normalized,
        content_sha256=compute_content_sha256(normalized),
        segments=segments,
        metadata=dict(metadata) if metadata else {},
    )


def load_markdown(
    text: str,
    *,
    source_uri: str,
    source_revision: str = "v1",
    metadata: Mapping[str, Any] | None = None,
) -> LoadedSource:
    """Load Markdown while tracking active ATX headings and preserving exact spans."""
    normalized = _normalize_newlines(text)
    if not normalized.strip():
        raise IngestionError(f"Markdown source {source_uri!r} contains no non-blank content.")

    lines = normalized.splitlines(keepends=True)
    segments: list[SourceSegment] = []
    current_section: str | None = None
    current_level: int | None = None

    block_start: int | None = None
    block_chunks: list[str] = []
    offset = 0

    def _flush_block() -> None:
        nonlocal block_start, block_chunks
        if block_start is None or not block_chunks:
            block_start = None
            block_chunks = []
            return
        raw_block = "".join(block_chunks)
        seg_meta: dict[str, Any] = {}
        if current_section is not None:
            seg_meta["section_title"] = current_section
        if current_level is not None:
            seg_meta["heading_level"] = current_level
        _append_trimmed_segment(
            segments,
            raw_block,
            piece_start=block_start,
            metadata=seg_meta,
        )
        block_start = None
        block_chunks = []

    for line in lines:
        stripped = line.strip()
        heading_match = _MD_HEADING_RE.match(stripped)
        if heading_match:
            _flush_block()
            current_level = len(heading_match.group(1))
            current_section = heading_match.group(2).strip()
            _append_trimmed_segment(
                segments,
                line,
                piece_start=offset,
                metadata={
                    "section_title": current_section,
                    "heading_level": current_level,
                    "is_heading": True,
                },
            )
        elif not stripped:
            _flush_block()
        else:
            if block_start is None:
                block_start = offset
            block_chunks.append(line)
        offset += len(line)

    _flush_block()

    if not segments:
        raise IngestionError(f"Markdown source {source_uri!r} yielded zero segments.")

    return LoadedSource(
        source_uri=source_uri,
        source_type=SourceType.MARKDOWN,
        source_revision=source_revision,
        full_text=normalized,
        content_sha256=compute_content_sha256(normalized),
        segments=segments,
        metadata=dict(metadata) if metadata else {},
    )


def load_conversation(
    turns: str | Sequence[ConversationTurn | Mapping[str, Any]],
    *,
    source_uri: str,
    source_revision: str = "v1",
    metadata: Mapping[str, Any] | None = None,
) -> LoadedSource:
    """Load structured conversation turns or JSONL logs with speaker & turn metadata."""
    parsed_turns: list[ConversationTurn] = []

    if isinstance(turns, str):
        for line_no, raw_line in enumerate(_normalize_newlines(turns).splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise IngestionError(
                    f"Malformed JSON on line {line_no} of conversation {source_uri!r}: {exc.msg}"
                ) from exc
            if not isinstance(payload, dict):
                raise IngestionError(
                    f"Conversation line {line_no} in {source_uri!r} must be a JSON object."
                )
            payload.setdefault("turn_index", len(parsed_turns))
            try:
                parsed_turns.append(ConversationTurn.model_validate(payload))
            except ValidationError as exc:
                raise IngestionError(
                    f"Invalid conversation turn on line {line_no} of {source_uri!r}: {exc}"
                ) from exc
    else:
        for idx, item in enumerate(turns):
            if isinstance(item, ConversationTurn):
                parsed_turns.append(item)
            else:
                payload = dict(item)
                payload.setdefault("turn_index", idx)
                try:
                    parsed_turns.append(ConversationTurn.model_validate(payload))
                except ValidationError as exc:
                    raise IngestionError(
                        f"Invalid conversation turn at index {idx} in {source_uri!r}: {exc}"
                    ) from exc

    if not parsed_turns:
        raise IngestionError(f"Conversation source {source_uri!r} contains no turns.")

    formatted_parts: list[str] = []
    segments: list[SourceSegment] = []
    cursor = 0
    for idx, turn in enumerate(parsed_turns):
        clean_content = _normalize_newlines(turn.content).strip()
        if not clean_content:
            raise IngestionError(
                f"Conversation turn {turn.turn_index} in {source_uri!r} has blank content."
            )
        rendered = f"[turn {turn.turn_index}] {turn.role}: {clean_content}"
        if idx > 0:
            formatted_parts.append("\n\n")
            cursor += 2
        start = cursor
        end = start + len(rendered)
        formatted_parts.append(rendered)
        cursor = end

        seg_meta: dict[str, Any] = {
            "speaker": turn.role,
            "turn_index": turn.turn_index,
        }
        if turn.timestamp is not None:
            seg_meta["timestamp"] = turn.timestamp
        if turn.metadata:
            seg_meta["turn_metadata"] = dict(turn.metadata)

        segments.append(
            SourceSegment(
                text=rendered,
                char_start=start,
                char_end=end,
                metadata=seg_meta,
            )
        )

    full_text = "".join(formatted_parts)
    doc_meta = dict(metadata) if metadata else {}
    doc_meta["turn_count"] = len(parsed_turns)
    return LoadedSource(
        source_uri=source_uri,
        source_type=SourceType.CONVERSATION,
        source_revision=source_revision,
        full_text=full_text,
        content_sha256=compute_content_sha256(full_text),
        segments=segments,
        metadata=doc_meta,
    )


def load_html(
    html: str,
    *,
    source_uri: str,
    source_revision: str = "v1",
    metadata: Mapping[str, Any] | None = None,
) -> LoadedSource:
    """Extract clean readable text and heading metadata from HTML markup."""
    if not html.strip():
        raise IngestionError(f"HTML source {source_uri!r} is empty.")

    soup = BeautifulSoup(html, "html.parser")
    for noise_tag in soup(["script", "style", "noscript", "template"]):
        noise_tag.decompose()

    doc_meta = dict(metadata) if metadata else {}
    if soup.title and soup.title.string and soup.title.string.strip():
        doc_meta["title"] = " ".join(soup.title.string.split())

    raw_blocks: list[tuple[str, dict[str, Any]]] = []
    current_section: str | None = None

    for tag in soup.find_all(_HTML_BLOCK_TAGS):
        # Skip block containers that wrap other extracted block tags to avoid duplication.
        if tag.name not in {"h1", "h2", "h3", "h4", "h5", "h6"} and tag.find(_HTML_BLOCK_TAGS):
            continue
        cleaned = " ".join(tag.get_text(" ", strip=True).split())
        if not cleaned:
            continue
        seg_meta: dict[str, Any] = {"html_tag": tag.name}
        if tag.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            current_section = cleaned
            seg_meta["section_title"] = current_section
            seg_meta["heading_level"] = int(tag.name[1])
            seg_meta["is_heading"] = True
        elif current_section is not None:
            seg_meta["section_title"] = current_section
        raw_blocks.append((cleaned, seg_meta))

    if not raw_blocks:
        fallback_text = " ".join(soup.get_text(" ", strip=True).split())
        if not fallback_text:
            raise IngestionError(f"HTML source {source_uri!r} contains no readable text.")
        raw_blocks.append((fallback_text, {}))

    parts: list[str] = []
    segments: list[SourceSegment] = []
    cursor = 0
    for idx, (block_text, seg_meta) in enumerate(raw_blocks):
        if idx > 0:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        end = start + len(block_text)
        parts.append(block_text)
        cursor = end
        segments.append(
            SourceSegment(
                text=block_text,
                char_start=start,
                char_end=end,
                metadata=seg_meta,
            )
        )

    full_text = "".join(parts)
    return LoadedSource(
        source_uri=source_uri,
        source_type=SourceType.HTML,
        source_revision=source_revision,
        full_text=full_text,
        content_sha256=compute_content_sha256(full_text),
        segments=segments,
        metadata=doc_meta,
    )


def load_pdf_bytes(
    data: bytes,
    *,
    source_uri: str,
    source_revision: str = "v1",
    metadata: Mapping[str, Any] | None = None,
) -> LoadedSource:
    """Extract per-page text from PDF bytes with exact page metadata and char spans."""
    if not data:
        raise IngestionError(f"PDF source {source_uri!r} is empty.")

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise IngestionError(f"Failed to parse PDF source {source_uri!r}: {exc}") from exc

    page_texts: list[tuple[int, str]] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            extracted = page.extract_text() or ""
        except Exception as exc:
            raise IngestionError(
                f"Failed to extract text from page {page_idx} of PDF {source_uri!r}: {exc}"
            ) from exc
        normalized_page = _normalize_newlines(extracted).strip()
        if normalized_page:
            page_texts.append((page_idx, normalized_page))

    if not page_texts:
        raise IngestionError(f"PDF source {source_uri!r} contains no extractable text.")

    parts: list[str] = []
    segments: list[SourceSegment] = []
    cursor = 0
    for idx, (page_num, page_text) in enumerate(page_texts):
        if idx > 0:
            parts.append("\n\n")
            cursor += 2
        page_start = cursor
        parts.append(page_text)
        cursor += len(page_text)
        page_segments = _extract_paragraph_spans(
            page_text,
            base_offset=page_start,
            base_metadata={"page_number": page_num},
        )
        segments.extend(page_segments)

    full_text = "".join(parts)
    doc_meta = dict(metadata) if metadata else {}
    doc_meta["page_count"] = len(reader.pages)
    return LoadedSource(
        source_uri=source_uri,
        source_type=SourceType.PDF,
        source_revision=source_revision,
        full_text=full_text,
        content_sha256=compute_content_sha256(full_text),
        segments=segments,
        metadata=doc_meta,
    )


def load_file(
    path: Path,
    *,
    source_type: SourceType | None = None,
    source_uri: str | None = None,
    source_revision: str = "v1",
    metadata: Mapping[str, Any] | None = None,
) -> LoadedSource:
    """Load a local file by inferred or explicit SourceType."""
    if not path.is_file():
        raise IngestionError(f"Source file does not exist: {path}")

    resolved_uri = source_uri or path.as_posix()
    resolved_type = source_type or _infer_source_type(path)

    if resolved_type == SourceType.PDF:
        return load_pdf_bytes(
            path.read_bytes(),
            source_uri=resolved_uri,
            source_revision=source_revision,
            metadata=metadata,
        )

    text = path.read_text(encoding="utf-8")
    if resolved_type == SourceType.MARKDOWN:
        return load_markdown(
            text,
            source_uri=resolved_uri,
            source_revision=source_revision,
            metadata=metadata,
        )
    if resolved_type == SourceType.CONVERSATION:
        return load_conversation(
            text,
            source_uri=resolved_uri,
            source_revision=source_revision,
            metadata=metadata,
        )
    if resolved_type == SourceType.HTML:
        return load_html(
            text,
            source_uri=resolved_uri,
            source_revision=source_revision,
            metadata=metadata,
        )
    return load_text(
        text,
        source_uri=resolved_uri,
        source_revision=source_revision,
        metadata=metadata,
    )


def _infer_source_type(path: Path) -> SourceType:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return SourceType.MARKDOWN
    if suffix == ".jsonl":
        return SourceType.CONVERSATION
    if suffix in {".html", ".htm"}:
        return SourceType.HTML
    if suffix == ".pdf":
        return SourceType.PDF
    return SourceType.TEXT

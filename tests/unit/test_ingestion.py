"""Offline unit tests for document/conversation ingestion loaders and TokenAwareChunker."""

from __future__ import annotations

from pathlib import Path

import pytest

from context_compiler.domain import IngestionError, SourceType
from context_compiler.ingestion import (
    TokenAwareChunker,
    load_conversation,
    load_file,
    load_html,
    load_markdown,
    load_pdf_bytes,
    load_text,
)
from context_compiler.tokenization import TokenCounter


def _build_minimal_pdf_bytes(pages: list[str]) -> bytes:
    """Build a valid multi-page minimal PDF in memory with zero external dependencies."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Helvetica Font
    page_obj_ids: list[int] = []
    content_obj_ids: list[int] = []
    next_id = 4
    for _ in pages:
        page_obj_ids.append(next_id)
        content_obj_ids.append(next_id + 1)
        next_id += 2

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids).encode("ascii")
    objects.append(
        b"<< /Type /Pages /Kids [" + kids + b"] /Count " + str(len(pages)).encode() + b" >>"
    )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for text, pid, cid in zip(pages, page_obj_ids, content_obj_ids, strict=True):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>"
        ).encode("ascii")
        content_dict = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
        assert pid == len(objects) + 1
        objects.append(page_dict)
        assert cid == len(objects) + 1
        objects.append(content_dict)

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    )
    buf.extend(trailer.encode("ascii"))
    return bytes(buf)


def test_load_text_and_markdown_preserve_exact_spans_and_headings() -> None:
    raw_text = "First paragraph about latency.\r\n\r\nSecond paragraph about provenance."
    loaded_txt = load_text(raw_text, source_uri="notes/readme.txt")
    assert loaded_txt.source_type == SourceType.TEXT
    assert len(loaded_txt.segments) == 2
    for seg in loaded_txt.segments:
        assert loaded_txt.full_text[seg.char_start : seg.char_end] == seg.text

    md = (
        "# Renewal Policy\n\n"
        "Customers must provide 60 days written notice before expiration.\n\n"
        "## Exceptions\n\n"
        "Enterprise agreements may negotiate a 30-day cure period.\n"
    )
    loaded_md = load_markdown(md, source_uri="docs/policy.md")
    assert loaded_md.source_type == SourceType.MARKDOWN
    assert loaded_md.segments[0].metadata["section_title"] == "Renewal Policy"
    assert loaded_md.segments[1].metadata["section_title"] == "Renewal Policy"
    assert loaded_md.segments[2].metadata["section_title"] == "Exceptions"
    assert loaded_md.segments[3].metadata["section_title"] == "Exceptions"
    for seg in loaded_md.segments:
        assert loaded_md.full_text[seg.char_start : seg.char_end] == seg.text

    with pytest.raises(IngestionError):
        load_text("   \n\n  ", source_uri="empty.txt")
    with pytest.raises(IngestionError):
        load_markdown("   ", source_uri="empty.md")


def test_load_conversation_jsonl_and_validation_errors() -> None:
    turn0 = (
        '{"role": "user", "content": "Our production region is ca-central-1.", '
        '"timestamp": "2026-12-26T10:00:00Z"}\n'
    )
    jsonl = (
        turn0
        + '{"role": "assistant", "content": "Noted: deployment pinned to ca-central-1."}\n'
        + '{"role": "user", "content": "Budget cap is 450 USD per month."}\n'
    )
    loaded = load_conversation(jsonl, source_uri="conv://session-42")
    assert loaded.source_type == SourceType.CONVERSATION
    assert loaded.metadata["turn_count"] == 3
    assert len(loaded.segments) == 3
    assert loaded.segments[0].metadata["speaker"] == "user"
    assert loaded.segments[0].metadata["turn_index"] == 0
    assert loaded.segments[0].metadata["timestamp"] == "2026-12-26T10:00:00Z"
    for seg in loaded.segments:
        assert loaded.full_text[seg.char_start : seg.char_end] == seg.text

    with pytest.raises(IngestionError, match="Malformed JSON"):
        load_conversation("{not valid json}\n", source_uri="bad.jsonl")
    with pytest.raises(IngestionError, match="Invalid conversation turn"):
        load_conversation('{"role": "user"}\n', source_uri="missing-content.jsonl")
    with pytest.raises(IngestionError, match="no turns"):
        load_conversation("\n  \n", source_uri="empty.jsonl")


def test_load_html_and_pdf_and_load_file_autodetect(tmp_path: Path) -> None:
    html = (
        "<html><head><title>Billing Spec</title>"
        "<style>body { color: red; }</style>"
        "<script>alert('ignore me');</script></head>"
        "<body><h1>Overview</h1><p>Invoices are issued on day 1.</p>"
        "<h2>Retries</h2><p>Failed payments retry after 48 hours.</p></body></html>"
    )
    loaded_html = load_html(html, source_uri="https://example.local/billing")
    assert loaded_html.metadata["title"] == "Billing Spec"
    assert "alert(" not in loaded_html.full_text
    assert "color: red" not in loaded_html.full_text
    assert any(s.metadata.get("section_title") == "Retries" for s in loaded_html.segments)
    for seg in loaded_html.segments:
        assert loaded_html.full_text[seg.char_start : seg.char_end] == seg.text

    pdf_bytes = _build_minimal_pdf_bytes(
        [
            "Page one covers FAISS vector search.",
            "Page two covers mandatory chunk provenance.",
        ]
    )
    loaded_pdf = load_pdf_bytes(pdf_bytes, source_uri="specs/design.pdf")
    assert loaded_pdf.source_type == SourceType.PDF
    assert loaded_pdf.metadata["page_count"] == 2
    assert loaded_pdf.segments[0].metadata["page_number"] == 1
    assert loaded_pdf.segments[1].metadata["page_number"] == 2
    assert "FAISS vector search" in loaded_pdf.full_text
    assert "mandatory chunk provenance" in loaded_pdf.full_text
    for seg in loaded_pdf.segments:
        assert loaded_pdf.full_text[seg.char_start : seg.char_end] == seg.text

    with pytest.raises(IngestionError):
        load_pdf_bytes(b"not a real pdf", source_uri="broken.pdf")

    # Verify load_file suffix inference
    md_path = tmp_path / "guide.md"
    md_path.write_text("# Title\n\nBody text.", encoding="utf-8")
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(pdf_bytes)

    assert load_file(md_path).source_type == SourceType.MARKDOWN
    assert load_file(pdf_path).source_type == SourceType.PDF
    with pytest.raises(IngestionError, match="does not exist"):
        load_file(tmp_path / "missing.txt")


def test_chunker_determinism_exact_spans_and_token_bounds() -> None:
    counter = TokenCounter()
    chunker = TokenAwareChunker(
        token_counter=counter,
        chunk_size_tokens=32,
        chunk_overlap_tokens=8,
    )
    text = "\n\n".join(
        [
            f"Paragraph {i}: The retention window for service alpha-{i} is {10 + i} days "
            f"and requires explicit audit logging before archive deletion."
            for i in range(1, 8)
        ]
    )
    loaded = load_text(text, source_uri="docs/retention.txt", source_revision="rev-1")

    doc_a, chunks_a = chunker.chunk_source(loaded, corpus_id="corp_1")
    doc_b, chunks_b = chunker.chunk_source(loaded, corpus_id="corp_1")

    # Re-ingesting identical content yields identical document_id and chunk_ids
    assert doc_a.document_id == doc_b.document_id
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert len(chunks_a) >= 4

    for idx, chunk in enumerate(chunks_a):
        assert chunk.chunk_index == idx
        assert chunk.token_count <= 32
        assert loaded.full_text[chunk.char_start : chunk.char_end] == chunk.text


def test_chunker_handles_oversized_sentence_and_conversation_turn_metadata() -> None:
    chunker = TokenAwareChunker(chunk_size_tokens=20, chunk_overlap_tokens=6)

    # Single long paragraph with long unspaced token + multi-sentence content
    long_doc = load_text(
        "Sentence one is concise. "
        + ("tokenword " * 35)
        + " "
        + ("x" * 120)
        + ". Final sentence ends here.",
        source_uri="docs/oversized.txt",
    )
    _, chunks = chunker.chunk_source(long_doc, corpus_id="corp_2")
    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.token_count <= 20
        assert long_doc.full_text[chunk.char_start : chunk.char_end] == chunk.text

    # Conversation chunking preserves turn indices & speakers metadata
    conv = load_conversation(
        [
            {"role": "user", "content": "We decided to target Python 3.12."},
            {"role": "assistant", "content": "Confirmed Python 3.12 target."},
            {"role": "user", "content": "Also keep FAISS local with IndexFlatIP."},
            {"role": "assistant", "content": "FAISS IndexFlatIP configured locally."},
        ],
        source_uri="conv://arch-1",
    )
    _, conv_chunks = chunker.chunk_source(conv, corpus_id="corp_2")
    assert len(conv_chunks) >= 2
    assert all("turn_indices" in c.metadata for c in conv_chunks)
    assert all("speakers" in c.metadata for c in conv_chunks)
    assert conv_chunks[0].metadata["start_turn"] == 0
    assert conv_chunks[-1].metadata["end_turn"] == 3

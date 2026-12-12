"""Tests for PDF and DOCX text extraction, ZIP-bomb defense, normalization, and chunking."""

from __future__ import annotations

from io import BytesIO
import zipfile

import docx
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from app.core.exceptions import ExtractionError
from app.services.extraction import (
    DOCX_MIME_TYPE,
    PDF_MIME_TYPE,
    extract_and_chunk_document,
    extract_docx_segments,
    extract_pdf_segments,
    normalize_text,
    validate_docx_archive,
)


def _make_pdf_with_pages(page_texts: list[str]) -> bytes:
    """Build a valid multi-page PDF with extractable Helvetica text streams."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font_dict)
        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        page[NameObject("/Resources")] = resources
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref

    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_docx_bytes(
    items: list[tuple[str, str | None]], table_rows: list[list[str]] | None = None
) -> bytes:
    """Build a valid DOCX archive with styled headings, paragraphs, and optional table."""
    document = docx.Document()
    for text, style in items:
        p = document.add_paragraph(text)
        if style is not None:
            p.style = style
    if table_rows:
        tbl = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    buf = BytesIO()
    document.save(buf)
    return buf.getvalue()


def _make_zip_bomb_docx(*, payload_bytes: int) -> bytes:
    """Build a valid DOCX-structured ZIP whose word/document.xml inflates massively."""
    buf = BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", b"A" * payload_bytes)
    return buf.getvalue()


def test_normalize_text_cleans_control_chars_and_whitespace() -> None:
    """Control characters and excessive spacing are normalized while keeping paragraphs."""
    raw = "SOP-101\x00   Batch   Record\r\n\r\n\r\n  Verify   pH\t7.2  "
    assert normalize_text(raw) == "SOP-101 Batch Record\n\nVerify pH 7.2"


def test_pdf_extraction_preserves_page_numbers_and_chunks() -> None:
    """PDF extraction emits 1-based page numbers and ordered chunks."""
    pdf_bytes = _make_pdf_with_pages(
        [
            "Quality Manual Section One Stability Testing",
            "Quality Manual Section Two Dissolution Limits",
        ]
    )
    segments = extract_pdf_segments(pdf_bytes)
    assert len(segments) == 2
    assert segments[0].page_number == 1
    assert "Stability Testing" in segments[0].text
    assert segments[1].page_number == 2
    assert "Dissolution Limits" in segments[1].text

    chunks = extract_and_chunk_document(
        pdf_bytes, PDF_MIME_TYPE, chunk_size=200, chunk_overlap=20
    )
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert all(c.section is None for c in chunks)


def test_docx_extraction_tracks_sections_and_paragraphs_without_page_numbers() -> None:
    """DOCX extraction preserves heading sections & paragraph indices with page_number=None."""
    docx_bytes = _make_docx_bytes(
        [
            ("1. Purpose", "Heading 1"),
            ("Applies to sterile manufacturing.", None),
            ("2. Acceptance Criteria", "Heading 1"),
            ("Endotoxin limit below 0.25 EU/mL.", None),
        ],
        table_rows=[["Parameter", "Limit"], ["pH", "6.8 - 7.4"]],
    )
    segments = extract_docx_segments(docx_bytes)
    assert all(seg.page_number is None for seg in segments)
    assert segments[0].section == "1. Purpose"
    assert segments[1].paragraph_start == 1
    assert segments[2].section == "2. Acceptance Criteria"
    assert any("pH | 6.8 - 7.4" in seg.text for seg in segments)

    chunks = extract_and_chunk_document(
        docx_bytes, DOCX_MIME_TYPE, chunk_size=500, chunk_overlap=50
    )
    assert len(chunks) >= 2
    assert all(chunk.page_number is None for chunk in chunks)
    assert chunks[0].paragraph_start == 0
    assert chunks[0].paragraph_end is not None and chunks[0].paragraph_end >= chunks[0].paragraph_start


def test_docx_zip_bomb_and_archive_validation() -> None:
    """ZIP-bomb ratios, oversized uncompressed members/totals, and traversal entries fail."""
    # High-compression payload (~2 MB of 'A' compresses to a few KB -> ratio >> 50)
    bomb_bytes = _make_zip_bomb_docx(payload_bytes=2 * 1024 * 1024)
    with pytest.raises(ExtractionError, match="compression ratio|uncompressed size"):
        validate_docx_archive(
            bomb_bytes,
            max_uncompressed_bytes=5 * 1024 * 1024,
            max_member_bytes=5 * 1024 * 1024,
            max_compression_ratio=50.0,
        )

    # Oversized uncompressed total with uncompressed STORED entries (ratio ~1.0)
    stored_buf = BytesIO()
    with zipfile.ZipFile(stored_buf, mode="w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", b"X" * 20_000)
    with pytest.raises(ExtractionError, match="uncompressed size"):
        extract_docx_segments(
            stored_buf.getvalue(),
            max_uncompressed_bytes=10_000,
            max_member_bytes=50_000,
        )

    # Zip path traversal entry
    traversal_buf = BytesIO()
    with zipfile.ZipFile(traversal_buf, mode="w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", "<w:document/>")
        archive.writestr("../../evil.xml", "<evil/>")
    with pytest.raises(ExtractionError, match="invalid entry path"):
        validate_docx_archive(traversal_buf.getvalue())


def test_extraction_rejects_empty_malformed_and_scanned_files() -> None:
    """Empty, malformed, encrypted, unsupported, and blank/scanned files raise ExtractionError."""
    blank_pdf = _make_pdf_with_pages(["   "])
    empty_docx = _make_docx_bytes([("   ", None)])

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret")
    enc_buf = BytesIO()
    writer.write(enc_buf)

    for bad_bytes, mime in (
        (b"", PDF_MIME_TYPE),
        (b"not-a-pdf", PDF_MIME_TYPE),
        (blank_pdf, PDF_MIME_TYPE),
        (enc_buf.getvalue(), PDF_MIME_TYPE),
        (b"", DOCX_MIME_TYPE),
        (b"PK\x03\x04broken", DOCX_MIME_TYPE),
        (empty_docx, DOCX_MIME_TYPE),
        (b"%PDF-1.4", "text/plain"),
    ):
        with pytest.raises(ExtractionError):
            extract_and_chunk_document(bad_bytes, mime)

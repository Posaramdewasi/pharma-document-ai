"""PDF and DOCX text extraction, normalization, and chunk preparation.

Scope notes (Phase 2):
- PDF extraction produces 1-based `page_number` references (`section=None`).
- DOCX extraction tracks heading `section` and 0-based paragraph indices
  (`page_number=None`; page numbers are never invented for DOCX).
- Scanned/image-only PDFs and OCR are out of scope and fail cleanly.
- No embeddings or vector calls are performed in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import re
import unicodedata
import zipfile

import docx
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.exceptions import ExtractionError
from app.models.domain import PreparedChunk

PDF_MIME_TYPE = "application/pdf"
DOCX_MIME_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)

DEFAULT_DOCX_MAX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
DEFAULT_DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES = 20 * 1024 * 1024
DEFAULT_DOCX_MAX_COMPRESSION_RATIO = 100.0
DEFAULT_DOCX_MAX_ARCHIVE_ENTRIES = 2000

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def validate_docx_archive(
    file_bytes: bytes,
    *,
    max_uncompressed_bytes: int = DEFAULT_DOCX_MAX_UNCOMPRESSED_BYTES,
    max_member_bytes: int = DEFAULT_DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES,
    max_compression_ratio: float = DEFAULT_DOCX_MAX_COMPRESSION_RATIO,
    max_entries: int = DEFAULT_DOCX_MAX_ARCHIVE_ENTRIES,
) -> None:
    """Validate DOCX ZIP archive metadata to prevent ZIP bombs and malformed files."""
    if not file_bytes:
        raise ExtractionError("Uploaded DOCX file is empty.")
    if not file_bytes.startswith(b"PK") or not zipfile.is_zipfile(BytesIO(file_bytes)):
        raise ExtractionError("Malformed DOCX file: invalid ZIP container.")

    try:
        with zipfile.ZipFile(BytesIO(file_bytes)) as archive:
            infos = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise ExtractionError("Malformed DOCX file: corrupt ZIP archive.") from exc

    if len(infos) > max_entries:
        raise ExtractionError("DOCX archive exceeds maximum allowed entry count.")

    total_uncompressed = 0
    seen_names: set[str] = set()
    for info in infos:
        normalized_name = info.filename.replace("\\", "/")
        if normalized_name.startswith("/") or ".." in normalized_name.split("/"):
            raise ExtractionError("Malformed DOCX archive: invalid entry path.")
        if info.file_size < 0 or info.compress_size < 0:
            raise ExtractionError("Malformed DOCX archive: invalid entry size.")
        if info.file_size > max_member_bytes:
            raise ExtractionError("DOCX archive entry exceeds maximum uncompressed size.")
        if info.file_size > 1024 and (
            info.compress_size == 0
            or (info.file_size / info.compress_size) > max_compression_ratio
        ):
            raise ExtractionError("Suspicious DOCX archive: compression ratio limit exceeded.")

        total_uncompressed += info.file_size
        if total_uncompressed > max_uncompressed_bytes:
            raise ExtractionError("DOCX archive exceeds maximum total uncompressed size.")
        seen_names.add(info.filename)

    compressed_len = max(1, len(file_bytes))
    if total_uncompressed > 1024 and (total_uncompressed / compressed_len) > max_compression_ratio:
        raise ExtractionError("Suspicious DOCX archive: overall compression ratio exceeded.")

    if "[Content_Types].xml" not in seen_names or "word/document.xml" not in seen_names:
        raise ExtractionError("Malformed DOCX file: missing required Word XML parts.")


@dataclass(frozen=True, slots=True)
class ExtractedSegment:
    """Normalized text segment with format-accurate provenance metadata."""

    text: str
    page_number: int | None = None
    section: str | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None


def normalize_text(raw_text: str) -> str:
    """Normalize extracted text while preserving paragraph line breaks."""
    text = unicodedata.normalize("NFC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def extract_pdf_segments(file_bytes: bytes) -> list[ExtractedSegment]:
    """Extract normalized page text from a PDF document with 1-based page numbers."""
    if not file_bytes:
        raise ExtractionError("Uploaded PDF file is empty.")

    try:
        reader = PdfReader(BytesIO(file_bytes))
    except PdfReadError as exc:
        raise ExtractionError("Malformed or unreadable PDF file.") from exc
    except Exception as exc:
        raise ExtractionError("Failed to parse PDF file.") from exc

    if reader.is_encrypted:
        raise ExtractionError("Encrypted PDF documents are not supported.")

    segments: list[ExtractedSegment] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:
            raise ExtractionError(f"Failed to extract text from PDF page {page_num}.") from exc
        cleaned = normalize_text(raw)
        if cleaned:
            segments.append(
                ExtractedSegment(
                    text=cleaned,
                    page_number=page_num,
                    section=None,
                    paragraph_start=None,
                    paragraph_end=None,
                )
            )

    if not segments:
        raise ExtractionError(
            "PDF contains no extractable text; scanned PDFs and OCR are not supported."
        )
    return segments


def _is_heading_style(style_name: str | None) -> bool:
    if not style_name:
        return False
    lowered = style_name.strip().lower()
    return lowered.startswith("heading") or lowered in {"title", "subtitle"}


def _iter_docx_blocks(doc: DocxDocument) -> list[Paragraph | Table]:
    blocks: list[Paragraph | Table] = []
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            blocks.append(Paragraph(child, doc))
        elif isinstance(child, CT_Tbl):
            blocks.append(Table(child, doc))
    return blocks


def extract_docx_segments(
    file_bytes: bytes,
    *,
    max_uncompressed_bytes: int = DEFAULT_DOCX_MAX_UNCOMPRESSED_BYTES,
    max_member_bytes: int = DEFAULT_DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES,
    max_compression_ratio: float = DEFAULT_DOCX_MAX_COMPRESSION_RATIO,
    max_entries: int = DEFAULT_DOCX_MAX_ARCHIVE_ENTRIES,
) -> list[ExtractedSegment]:
    """Extract normalized DOCX segments with section headings and 0-based paragraphs.

    Never invents `page_number` values for DOCX files (`page_number=None`).
    """
    validate_docx_archive(
        file_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_member_bytes=max_member_bytes,
        max_compression_ratio=max_compression_ratio,
        max_entries=max_entries,
    )

    try:
        document = docx.Document(BytesIO(file_bytes))
    except Exception as exc:
        raise ExtractionError("Malformed or unreadable DOCX file.") from exc

    segments: list[ExtractedSegment] = []
    current_section: str | None = None
    paragraph_idx = 0

    for block in _iter_docx_blocks(document):
        if isinstance(block, Paragraph):
            text = normalize_text(block.text)
            style_name = block.style.name if block.style is not None else None
            if text:
                if _is_heading_style(style_name):
                    current_section = text[:200]
                segments.append(
                    ExtractedSegment(
                        text=text,
                        page_number=None,
                        section=current_section,
                        paragraph_start=paragraph_idx,
                        paragraph_end=paragraph_idx,
                    )
                )
            paragraph_idx += 1
        else:
            row_texts: list[str] = []
            for row in block.rows:
                cells = [normalize_text(cell.text) for cell in row.cells]
                non_empty_cells = [c for c in cells if c]
                if non_empty_cells:
                    row_texts.append(" | ".join(non_empty_cells))
            table_text = normalize_text("\n".join(row_texts))
            if table_text:
                anchor = paragraph_idx - 1 if paragraph_idx > 0 else None
                segments.append(
                    ExtractedSegment(
                        text=table_text,
                        page_number=None,
                        section=current_section,
                        paragraph_start=anchor,
                        paragraph_end=anchor,
                    )
                )

    if not segments:
        raise ExtractionError("DOCX document contains no extractable text.")
    return segments


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split oversized segment text into bounded windows with word-aware boundaries."""
    if len(text) <= chunk_size:
        return [text]

    pieces: list[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            split_at = text.rfind(" ", start + max(1, chunk_size // 2), end)
            if split_at != -1:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= text_len:
            break
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start
    return pieces


def _flush_buffer(
    chunks: list[PreparedChunk],
    buffer: list[ExtractedSegment],
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    if not buffer:
        return

    combined_text = "\n\n".join(seg.text for seg in buffer).strip()
    page_number = buffer[0].page_number
    section = buffer[0].section
    para_starts = [seg.paragraph_start for seg in buffer if seg.paragraph_start is not None]
    para_ends = [seg.paragraph_end for seg in buffer if seg.paragraph_end is not None]
    p_start = min(para_starts) if para_starts else None
    p_end = max(para_ends) if para_ends else None

    for part in _split_long_text(combined_text, chunk_size, chunk_overlap):
        chunks.append(
            PreparedChunk(
                chunk_index=len(chunks),
                chunk_text=part,
                page_number=page_number,
                section=section,
                paragraph_start=p_start,
                paragraph_end=p_end,
            )
        )


def prepare_chunks(
    segments: list[ExtractedSegment],
    *,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
) -> list[PreparedChunk]:
    """Combine or split extracted segments into ordered chunks with provenance."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")
    if not segments:
        raise ExtractionError("No extracted segments available for chunking.")

    chunks: list[PreparedChunk] = []
    buffer: list[ExtractedSegment] = []
    buffer_len = 0

    for seg in segments:
        can_merge = (
            bool(buffer)
            and buffer[0].page_number == seg.page_number
            and buffer[0].section == seg.section
            and (buffer_len + 2 + len(seg.text)) <= chunk_size
        )
        if can_merge:
            buffer.append(seg)
            buffer_len += 2 + len(seg.text)
            continue

        _flush_buffer(chunks, buffer, chunk_size, chunk_overlap)
        buffer = [seg]
        buffer_len = len(seg.text)

    _flush_buffer(chunks, buffer, chunk_size, chunk_overlap)

    if not chunks:
        raise ExtractionError("Document produced no non-empty chunks.")
    return chunks


def extract_and_chunk_document(
    file_bytes: bytes,
    mime_type: str,
    *,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    docx_max_uncompressed_bytes: int = DEFAULT_DOCX_MAX_UNCOMPRESSED_BYTES,
    docx_max_member_bytes: int = DEFAULT_DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES,
    docx_max_compression_ratio: float = DEFAULT_DOCX_MAX_COMPRESSION_RATIO,
    docx_max_entries: int = DEFAULT_DOCX_MAX_ARCHIVE_ENTRIES,
) -> list[PreparedChunk]:
    """Extract text by MIME type, normalize it, and prepare ordered chunks."""
    if mime_type == PDF_MIME_TYPE:
        segments = extract_pdf_segments(file_bytes)
    elif mime_type == DOCX_MIME_TYPE:
        segments = extract_docx_segments(
            file_bytes,
            max_uncompressed_bytes=docx_max_uncompressed_bytes,
            max_member_bytes=docx_max_member_bytes,
            max_compression_ratio=docx_max_compression_ratio,
            max_entries=docx_max_entries,
        )
    else:
        raise ExtractionError(f"Unsupported MIME type for extraction: {mime_type}")

    return prepare_chunks(
        segments,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

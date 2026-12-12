"""Document chunks repository for public.document_chunks (Phase 2: text/metadata only)."""

from __future__ import annotations

from typing import Any, Protocol
from uuid import UUID

from supabase import Client

from app.models.domain import DocumentChunkRecord, PreparedChunk
from app.repositories.base import parse_optional_datetime, parse_uuid


class DocumentChunkRepositoryProtocol(Protocol):
    """Contract for document chunk persistence (without embeddings in Phase 2)."""

    def replace_for_document(
        self, document_id: UUID, chunks: list[PreparedChunk], *, batch_size: int = 500
    ) -> list[DocumentChunkRecord]:
        """Replace all chunks for a document with prepared text/metadata chunks."""

    def list_for_document(self, document_id: UUID) -> list[DocumentChunkRecord]:
        """List ordered chunks for a document."""


def _row_to_chunk(row: dict[str, Any]) -> DocumentChunkRecord:
    return DocumentChunkRecord(
        id=parse_uuid(row["id"]),
        document_id=parse_uuid(row["document_id"]),
        chunk_index=int(row["chunk_index"]),
        chunk_text=row["chunk_text"],
        page_number=row.get("page_number"),
        section=row.get("section"),
        paragraph_start=row.get("paragraph_start"),
        paragraph_end=row.get("paragraph_end"),
        embedding_model=row.get("embedding_model"),
        created_at=parse_optional_datetime(row.get("created_at")),
    )


def _chunk_to_rpc_dict(chunk: PreparedChunk) -> dict[str, Any]:
    return {
        "chunk_index": chunk.chunk_index,
        "chunk_text": chunk.chunk_text,
        "page_number": chunk.page_number,
        "section": chunk.section,
        "paragraph_start": chunk.paragraph_start,
        "paragraph_end": chunk.paragraph_end,
    }


class SupabaseDocumentChunkRepository:
    """Supabase PostgREST repository for public.document_chunks (service-role)."""

    def __init__(self, client: Client) -> None:
        self._client = client

    def replace_for_document(
        self, document_id: UUID, chunks: list[PreparedChunk], *, batch_size: int = 500
    ) -> list[DocumentChunkRecord]:
        """Atomically replace chunks via PostgreSQL RPC, batching large collections.

        Both `embedding` and `embedding_model` are stored as NULL inside the
        RPCs to preserve `chk_document_chunks_embedding_model_sync` until Phase 3.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        if not chunks:
            self._client.rpc(
                "replace_document_chunks",
                {"p_document_id": str(document_id), "p_chunks": []},
            ).execute()
            return []

        first_batch = [_chunk_to_rpc_dict(c) for c in chunks[:batch_size]]
        resp = self._client.rpc(
            "replace_document_chunks",
            {"p_document_id": str(document_id), "p_chunks": first_batch},
        ).execute()
        inserted: list[DocumentChunkRecord] = [_row_to_chunk(row) for row in (resp.data or [])]

        for offset in range(batch_size, len(chunks), batch_size):
            batch = [_chunk_to_rpc_dict(c) for c in chunks[offset : offset + batch_size]]
            batch_resp = self._client.rpc(
                "append_document_chunks",
                {"p_document_id": str(document_id), "p_chunks": batch},
            ).execute()
            inserted.extend(_row_to_chunk(row) for row in (batch_resp.data or []))

        return inserted

    def list_for_document(self, document_id: UUID) -> list[DocumentChunkRecord]:
        """Return ordered chunks for document_id."""
        resp = (
            self._client.table("document_chunks")
            .select(
                "id, document_id, chunk_index, chunk_text, page_number, "
                "section, paragraph_start, paragraph_end, embedding_model, created_at"
            )
            .eq("document_id", str(document_id))
            .order("chunk_index", desc=False)
            .execute()
        )
        return [_row_to_chunk(row) for row in (resp.data or [])]

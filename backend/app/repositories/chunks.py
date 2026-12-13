"""Document chunks repository and pgvector similarity search for public.document_chunks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import time
from typing import Any, Protocol
from uuid import UUID

from supabase import Client

from app.core.exceptions import EmbeddingError
from app.models.domain import (
    DocumentChunkRecord,
    PreparedChunk,
    RetrievedChunk,
    UserRole,
)
from app.repositories.base import (
    IDEMPOTENT_TRANSPORT_EXCEPTIONS,
    PRE_RESPONSE_TRANSPORT_EXCEPTIONS,
    execute_with_transport_retry,
    parse_optional_datetime,
    parse_uuid,
)
from app.services.embeddings import validate_embedding_vector


class DocumentChunkRepositoryProtocol(Protocol):
    """Contract for document chunk persistence and permission-filtered vector search."""

    def replace_for_document(
        self, document_id: UUID, chunks: list[PreparedChunk], *, batch_size: int = 500
    ) -> list[DocumentChunkRecord]:
        """Replace all chunks for a document with prepared chunks and embeddings."""

    def list_for_document(self, document_id: UUID) -> list[DocumentChunkRecord]:
        """List ordered chunks for a document."""

    def match_authorized(
        self,
        *,
        caller_id: UUID,
        caller_role: UserRole,
        query_embedding: Sequence[float],
        limit: int = 6,
        min_similarity: float = 0.0,
        document_ids: list[UUID] | None = None,
    ) -> list[RetrievedChunk]:
        """Run permission-filtered cosine similarity search over ready document chunks."""


def _parse_vector(value: Any) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parsed = json.loads(value)
        return tuple(float(x) for x in parsed)
    if isinstance(value, (list, tuple)):
        return tuple(float(x) for x in value)
    return None


def _format_vector_literal(vec: Sequence[float], expected_dimension: int = 1024) -> str:
    """Validate finite non-zero 1024-dim vector and format pgvector literal."""
    validated = validate_embedding_vector(vec, expected_dimension)
    return f"[{','.join(repr(coord) for coord in validated)}]"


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
        embedding=_parse_vector(row.get("embedding")),
    )


def _row_to_retrieved_chunk(row: dict[str, Any]) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=parse_uuid(row["chunk_id"]),
        document_id=parse_uuid(row["document_id"]),
        document_title=row["document_title"],
        original_filename=row["original_filename"],
        mime_type=row["mime_type"],
        chunk_index=int(row["chunk_index"]),
        chunk_text=row["chunk_text"],
        similarity=float(row["similarity"]),
        page_number=row.get("page_number"),
        section=row.get("section"),
        paragraph_start=row.get("paragraph_start"),
        paragraph_end=row.get("paragraph_end"),
        embedding_model=row.get("embedding_model"),
    )


def _chunk_to_rpc_dict(chunk: PreparedChunk, expected_dimension: int = 1024) -> dict[str, Any]:
    if chunk.embedding is None:
        raise EmbeddingError("Chunk persistence requires a non-null 1024-dimensional embedding.")
    if chunk.embedding_model is None or not chunk.embedding_model.strip():
        raise EmbeddingError("Chunk persistence requires a non-blank embedding_model.")
    return {
        "chunk_index": chunk.chunk_index,
        "chunk_text": chunk.chunk_text,
        "page_number": chunk.page_number,
        "section": chunk.section,
        "paragraph_start": chunk.paragraph_start,
        "paragraph_end": chunk.paragraph_end,
        "embedding": _format_vector_literal(chunk.embedding, expected_dimension),
        "embedding_model": chunk.embedding_model.strip(),
    }


class SupabaseDocumentChunkRepository:
    """Supabase PostgREST repository for public.document_chunks (service-role)."""

    def __init__(
        self,
        client: Client,
        *,
        max_transport_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._max_transport_retries = max_transport_retries
        self._sleep_fn = sleep_fn

    def replace_for_document(
        self, document_id: UUID, chunks: list[PreparedChunk], *, batch_size: int = 500
    ) -> list[DocumentChunkRecord]:
        """Atomically replace chunks and embeddings via PostgreSQL RPC."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        if not chunks:
            execute_with_transport_retry(
                lambda: self._client.rpc(
                    "replace_document_chunks",
                    {"p_document_id": str(document_id), "p_chunks": []},
                ).execute(),
                operation_name="replace_document_chunks",
                max_retries=self._max_transport_retries,
                retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
                sleep_fn=self._sleep_fn,
            )
            return []

        first_batch = [_chunk_to_rpc_dict(c) for c in chunks[:batch_size]]
        resp = execute_with_transport_retry(
            lambda: self._client.rpc(
                "replace_document_chunks",
                {"p_document_id": str(document_id), "p_chunks": first_batch},
            ).execute(),
            operation_name="replace_document_chunks",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        inserted: list[DocumentChunkRecord] = [_row_to_chunk(row) for row in (resp.data or [])]

        for offset in range(batch_size, len(chunks), batch_size):
            batch = [_chunk_to_rpc_dict(c) for c in chunks[offset : offset + batch_size]]
            batch_resp = execute_with_transport_retry(
                lambda batch_payload=batch: self._client.rpc(
                    "append_document_chunks",
                    {"p_document_id": str(document_id), "p_chunks": batch_payload},
                ).execute(),
                operation_name="append_document_chunks",
                max_retries=self._max_transport_retries,
                retry_exceptions=PRE_RESPONSE_TRANSPORT_EXCEPTIONS,
                sleep_fn=self._sleep_fn,
            )
            inserted.extend(_row_to_chunk(row) for row in (batch_resp.data or []))

        return inserted

    def list_for_document(self, document_id: UUID) -> list[DocumentChunkRecord]:
        """Return ordered chunks for document_id."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("document_chunks")
                .select(
                    "id, document_id, chunk_index, chunk_text, page_number, "
                    "section, paragraph_start, paragraph_end, embedding_model, created_at"
                )
                .eq("document_id", str(document_id))
                .order("chunk_index", desc=False)
                .execute()
            ),
            operation_name="list_document_chunks",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        return [_row_to_chunk(row) for row in (resp.data or [])]

    def match_authorized(
        self,
        *,
        caller_id: UUID,
        caller_role: UserRole,
        query_embedding: Sequence[float],
        limit: int = 6,
        min_similarity: float = 0.0,
        document_ids: list[UUID] | None = None,
    ) -> list[RetrievedChunk]:
        """Execute permission-filtered cosine similarity search via PostgreSQL RPC."""
        _ = caller_role  # Authoritative role lookup happens inside match_document_chunks RPC.
        params: dict[str, Any] = {
            "p_caller_id": str(caller_id),
            "p_query_embedding": _format_vector_literal(query_embedding),
            "p_match_count": int(limit),
            "p_min_similarity": float(min_similarity),
            "p_document_ids": [str(doc_id) for doc_id in document_ids]
            if document_ids
            else None,
        }
        resp = execute_with_transport_retry(
            lambda: self._client.rpc("match_document_chunks", params).execute(),
            operation_name="match_document_chunks",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        return [_row_to_retrieved_chunk(row) for row in (resp.data or [])]

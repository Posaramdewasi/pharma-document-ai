"""Document repository for public.documents."""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any, Protocol
from uuid import UUID

from supabase import Client

from app.core.exceptions import ConflictError, NotFoundError
from app.models.domain import DocumentRecord, DocumentStatus
from app.repositories.base import (
    IDEMPOTENT_TRANSPORT_EXCEPTIONS,
    execute_with_transport_retry,
    parse_datetime,
    parse_uuid,
)


class DocumentRepositoryProtocol(Protocol):
    """Contract for document metadata persistence."""

    def create(
        self,
        *,
        document_id: UUID,
        owner_id: UUID,
        title: str,
        original_filename: str,
        storage_path: str,
        mime_type: str,
        file_size: int,
    ) -> DocumentRecord:
        """Insert a new document row in initial pending status."""

    def get_by_id(self, document_id: UUID) -> DocumentRecord | None:
        """Return document metadata by ID, or None if missing."""

    def list_all(self) -> list[DocumentRecord]:
        """List all documents ordered newest first (admin scope)."""

    def list_accessible_by_ids(
        self, user_id: UUID, shared_document_ids: list[UUID]
    ) -> list[DocumentRecord]:
        """List documents owned by user_id or in shared_document_ids."""

    def update_title(self, document_id: UUID, title: str) -> DocumentRecord:
        """Update document title."""

    def update_status(self, document_id: UUID, status: DocumentStatus) -> DocumentRecord:
        """Update document lifecycle status."""

    def delete_by_id(self, document_id: UUID) -> None:
        """Delete document row by ID."""


def _row_to_document(row: dict[str, Any]) -> DocumentRecord:
    return DocumentRecord(
        id=parse_uuid(row["id"]),
        owner_id=parse_uuid(row["owner_id"]),
        title=row["title"],
        original_filename=row["original_filename"],
        storage_path=row["storage_path"],
        mime_type=row["mime_type"],
        file_size=int(row["file_size"]),
        status=DocumentStatus(row["status"]),
        created_at=parse_datetime(row["created_at"]),
        updated_at=parse_datetime(row["updated_at"]),
    )


class SupabaseDocumentRepository:
    """Supabase PostgREST repository for public.documents (service-role)."""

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

    def create(
        self,
        *,
        document_id: UUID,
        owner_id: UUID,
        title: str,
        original_filename: str,
        storage_path: str,
        mime_type: str,
        file_size: int,
    ) -> DocumentRecord:
        """Insert a document in pending status."""
        payload = {
            "id": str(document_id),
            "owner_id": str(owner_id),
            "title": title,
            "original_filename": original_filename,
            "storage_path": storage_path,
            "mime_type": mime_type,
            "file_size": file_size,
            "status": DocumentStatus.PENDING.value,
        }
        try:
            resp = self._client.table("documents").insert(payload).execute()
        except Exception as exc:
            raise ConflictError("Could not create document record.") from exc
        rows = resp.data or []
        if not rows:
            raise ConflictError("Document insert returned no data.")
        return _row_to_document(rows[0])

    def get_by_id(self, document_id: UUID) -> DocumentRecord | None:
        """Fetch a single document by ID."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("documents")
                .select("*")
                .eq("id", str(document_id))
                .limit(1)
                .execute()
            ),
            operation_name="documents.get_by_id",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        rows = resp.data or []
        return _row_to_document(rows[0]) if rows else None

    def list_all(self) -> list[DocumentRecord]:
        """List all documents ordered by created_at DESC."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("documents")
                .select("*")
                .order("created_at", desc=True)
                .execute()
            ),
            operation_name="documents.list_all",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        return [_row_to_document(row) for row in (resp.data or [])]

    def list_accessible_by_ids(
        self, user_id: UUID, shared_document_ids: list[UUID]
    ) -> list[DocumentRecord]:
        """List documents owned by user_id or explicitly shared via shared_document_ids."""
        def _query():
            query = self._client.table("documents").select("*")
            if shared_document_ids:
                shared_csv = ",".join(str(doc_id) for doc_id in shared_document_ids)
                query = query.or_(f"owner_id.eq.{user_id},id.in.({shared_csv})")
            else:
                query = query.eq("owner_id", str(user_id))
            return query.order("created_at", desc=True).execute()

        resp = execute_with_transport_retry(
            _query,
            operation_name="documents.list_accessible_by_ids",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        return [_row_to_document(row) for row in (resp.data or [])]

    def update_title(self, document_id: UUID, title: str) -> DocumentRecord:
        """Update document title."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("documents")
                .update({"title": title})
                .eq("id", str(document_id))
                .execute()
            ),
            operation_name="documents.update_title",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        rows = resp.data or []
        if not rows:
            raise NotFoundError("Document was not found.")
        return _row_to_document(rows[0])

    def update_status(self, document_id: UUID, status: DocumentStatus) -> DocumentRecord:
        """Update document lifecycle status."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("documents")
                .update({"status": status.value})
                .eq("id", str(document_id))
                .execute()
            ),
            operation_name="documents.update_status",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        rows = resp.data or []
        if not rows:
            raise NotFoundError("Document was not found.")
        return _row_to_document(rows[0])

    def delete_by_id(self, document_id: UUID) -> None:
        """Delete document row by ID."""
        resp = (
            self._client.table("documents")
            .delete()
            .eq("id", str(document_id))
            .execute()
        )
        if not (resp.data or []):
            raise NotFoundError("Document was not found.")

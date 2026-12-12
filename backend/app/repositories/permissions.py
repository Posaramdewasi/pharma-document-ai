"""Document permissions repository for public.document_permissions."""

from __future__ import annotations

from typing import Any, Protocol
from uuid import UUID

from supabase import Client

from app.core.exceptions import ConflictError, NotFoundError
from app.models.domain import DocumentPermissionRecord, PermissionLevel
from app.repositories.base import parse_datetime, parse_uuid


class DocumentPermissionRepositoryProtocol(Protocol):
    """Contract for document sharing persistence."""

    def get_for_user_and_document(
        self, document_id: UUID, user_id: UUID
    ) -> DocumentPermissionRecord | None:
        """Return permission record for a specific user on a document."""

    def list_shared_document_ids_for_user(self, user_id: UUID) -> list[UUID]:
        """Return all document IDs explicitly shared with user_id."""

    def list_for_document(self, document_id: UUID) -> list[DocumentPermissionRecord]:
        """List all explicit permissions granted for document_id."""

    def create(
        self,
        *,
        document_id: UUID,
        user_id: UUID,
        granted_by: UUID,
        permission_level: PermissionLevel,
    ) -> DocumentPermissionRecord:
        """Grant a new document permission."""

    def update_level(
        self,
        *,
        document_id: UUID,
        user_id: UUID,
        permission_level: PermissionLevel,
    ) -> DocumentPermissionRecord:
        """Update an existing user's permission level on a document."""

    def delete_for_user_and_document(self, document_id: UUID, user_id: UUID) -> None:
        """Revoke a user's explicit permission on a document."""


def _row_to_permission(row: dict[str, Any]) -> DocumentPermissionRecord:
    return DocumentPermissionRecord(
        id=parse_uuid(row["id"]),
        document_id=parse_uuid(row["document_id"]),
        user_id=parse_uuid(row["user_id"]),
        granted_by=parse_uuid(row["granted_by"]),
        permission_level=PermissionLevel(row["permission_level"]),
        created_at=parse_datetime(row["created_at"]),
    )


class SupabaseDocumentPermissionRepository:
    """Supabase PostgREST repository for public.document_permissions (service-role)."""

    def __init__(self, client: Client) -> None:
        self._client = client

    def get_for_user_and_document(
        self, document_id: UUID, user_id: UUID
    ) -> DocumentPermissionRecord | None:
        """Return permission grant for (document_id, user_id), or None."""
        resp = (
            self._client.table("document_permissions")
            .select("*")
            .eq("document_id", str(document_id))
            .eq("user_id", str(user_id))
            .limit(1)
            .execute()
        )
        rows = resp.data or []
        return _row_to_permission(rows[0]) if rows else None

    def list_shared_document_ids_for_user(self, user_id: UUID) -> list[UUID]:
        """Return all document IDs shared with user_id."""
        resp = (
            self._client.table("document_permissions")
            .select("document_id")
            .eq("user_id", str(user_id))
            .execute()
        )
        return [parse_uuid(row["document_id"]) for row in (resp.data or [])]

    def list_for_document(self, document_id: UUID) -> list[DocumentPermissionRecord]:
        """List all permission grants on a document."""
        resp = (
            self._client.table("document_permissions")
            .select("*")
            .eq("document_id", str(document_id))
            .order("created_at", desc=False)
            .execute()
        )
        return [_row_to_permission(row) for row in (resp.data or [])]

    def create(
        self,
        *,
        document_id: UUID,
        user_id: UUID,
        granted_by: UUID,
        permission_level: PermissionLevel,
    ) -> DocumentPermissionRecord:
        """Insert a new permission grant."""
        payload = {
            "document_id": str(document_id),
            "user_id": str(user_id),
            "granted_by": str(granted_by),
            "permission_level": permission_level.value,
        }
        try:
            resp = self._client.table("document_permissions").insert(payload).execute()
        except Exception as exc:
            raise ConflictError("Permission already exists or violates constraints.") from exc
        rows = resp.data or []
        if not rows:
            raise ConflictError("Permission insert returned no data.")
        return _row_to_permission(rows[0])

    def update_level(
        self,
        *,
        document_id: UUID,
        user_id: UUID,
        permission_level: PermissionLevel,
    ) -> DocumentPermissionRecord:
        """Update an existing permission level."""
        resp = (
            self._client.table("document_permissions")
            .update({"permission_level": permission_level.value})
            .eq("document_id", str(document_id))
            .eq("user_id", str(user_id))
            .execute()
        )
        rows = resp.data or []
        if not rows:
            raise NotFoundError("Permission grant was not found.")
        return _row_to_permission(rows[0])

    def delete_for_user_and_document(self, document_id: UUID, user_id: UUID) -> None:
        """Delete a permission grant."""
        resp = (
            self._client.table("document_permissions")
            .delete()
            .eq("document_id", str(document_id))
            .eq("user_id", str(user_id))
            .execute()
        )
        if not (resp.data or []):
            raise NotFoundError("Permission grant was not found.")

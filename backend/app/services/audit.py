"""Audit logging service that enforces metadata hygiene."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from app.models.domain import AuditLogEntry
from app.repositories.audit_logs import AuditLogRepositoryProtocol

FORBIDDEN_METADATA_KEYS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "jwt",
        "authorization",
        "api_key",
        "service_role_key",
        "chunk_text",
        "content",
        "document_text",
        "raw_text",
        "file_bytes",
    }
)


def sanitize_audit_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Remove forbidden sensitive or document-content keys from audit metadata."""
    if not metadata:
        return {}

    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        lowered = str(key).strip().lower()
        if lowered in FORBIDDEN_METADATA_KEYS or any(
            bad in lowered for bad in ("password", "token", "secret", "jwt")
        ):
            continue
        if isinstance(value, dict):
            cleaned[key] = sanitize_audit_metadata(value)
        elif isinstance(value, UUID):
            cleaned[key] = str(value)
        else:
            cleaned[key] = value
    return cleaned


class AuditService:
    """Writes sanitized, append-only security audit events."""

    def __init__(self, repository: AuditLogRepositoryProtocol) -> None:
        self._repository = repository

    def record(
        self,
        *,
        actor_id: UUID | None,
        action: str,
        resource_type: str,
        resource_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Persist an audit event after stripping forbidden sensitive fields."""
        entry = AuditLogEntry(
            actor_id=actor_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            metadata=sanitize_audit_metadata(metadata),
        )
        self._repository.append(entry)

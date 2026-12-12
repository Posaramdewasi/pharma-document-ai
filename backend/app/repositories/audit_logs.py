"""Append-only audit log repository for public.audit_logs."""

from __future__ import annotations

from typing import Protocol

from supabase import Client

from app.models.domain import AuditLogEntry


class AuditLogRepositoryProtocol(Protocol):
    """Contract for append-only audit trail persistence."""

    def append(self, entry: AuditLogEntry) -> None:
        """Persist an immutable audit log entry."""


class SupabaseAuditLogRepository:
    """Supabase PostgREST repository for public.audit_logs (insert-only via service-role)."""

    def __init__(self, client: Client) -> None:
        self._client = client

    def append(self, entry: AuditLogEntry) -> None:
        """Insert a single audit log row (updates/deletes are forbidden by DB)."""
        payload = {
            "actor_id": str(entry.actor_id) if entry.actor_id is not None else None,
            "action": entry.action,
            "resource_type": entry.resource_type,
            "resource_id": str(entry.resource_id) if entry.resource_id is not None else None,
            "metadata": entry.metadata,
        }
        self._client.table("audit_logs").insert(payload).execute()

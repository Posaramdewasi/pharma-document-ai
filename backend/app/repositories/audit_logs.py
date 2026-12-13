"""Append-only audit log repository for public.audit_logs."""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Protocol

from supabase import Client

from app.models.domain import AuditLogEntry
from app.repositories.base import PRE_RESPONSE_TRANSPORT_EXCEPTIONS, execute_with_transport_retry


class AuditLogRepositoryProtocol(Protocol):
    """Contract for append-only audit trail persistence."""

    def append(self, entry: AuditLogEntry) -> None:
        """Persist an immutable audit log entry."""


class SupabaseAuditLogRepository:
    """Supabase PostgREST repository for public.audit_logs (insert-only via service-role)."""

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

    def append(self, entry: AuditLogEntry) -> None:
        """Insert a single audit log row (updates/deletes are forbidden by DB)."""
        payload = {
            "actor_id": str(entry.actor_id) if entry.actor_id is not None else None,
            "action": entry.action,
            "resource_type": entry.resource_type,
            "resource_id": str(entry.resource_id) if entry.resource_id is not None else None,
            "metadata": entry.metadata,
        }
        execute_with_transport_retry(
            lambda: self._client.table("audit_logs").insert(payload).execute(),
            operation_name="audit_logs.append",
            max_retries=self._max_transport_retries,
            retry_exceptions=PRE_RESPONSE_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )

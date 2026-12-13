"""Ingestion jobs repository for public.ingestion_jobs (database-backed queue)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import time
from typing import Any, Protocol
from uuid import UUID

from supabase import Client

from app.core.exceptions import ConflictError, InvalidStateTransitionError, NotFoundError
from app.models.domain import IngestionJobRecord, IngestionJobStatus
from app.repositories.base import (
    IDEMPOTENT_TRANSPORT_EXCEPTIONS,
    PRE_RESPONSE_TRANSPORT_EXCEPTIONS,
    execute_with_transport_retry,
    parse_datetime,
    parse_optional_datetime,
    parse_uuid,
)


class IngestionJobRepositoryProtocol(Protocol):
    """Contract for database-backed ingestion job queue operations."""

    def create_queued(self, document_id: UUID) -> IngestionJobRecord:
        """Enqueue a new ingestion job for document_id."""

    def get_latest_for_document(self, document_id: UUID) -> IngestionJobRecord | None:
        """Return the most recently created ingestion job for document_id."""

    def get_active_for_document(self, document_id: UUID) -> IngestionJobRecord | None:
        """Return an active (queued or processing) job for document_id if one exists."""

    def list_claimable_candidates(
        self, now: datetime, limit: int = 10
    ) -> list[IngestionJobRecord]:
        """List queued jobs and failed jobs whose next_retry_at has elapsed."""

    def list_stale_processing_jobs(
        self, stale_before: datetime, limit: int = 10
    ) -> list[IngestionJobRecord]:
        """List processing jobs whose updated_at is older than stale_before."""

    def try_claim_job(self, job: IngestionJobRecord) -> IngestionJobRecord | None:
        """Atomically claim a queued/failed job using compare-and-set on status."""

    def mark_succeeded(self, job_id: UUID) -> IngestionJobRecord:
        """Mark a processing job as succeeded."""

    def mark_failed(
        self,
        job_id: UUID,
        *,
        error_message: str,
        next_retry_at: datetime | None,
        expected_status: IngestionJobStatus = IngestionJobStatus.PROCESSING,
    ) -> IngestionJobRecord | None:
        """Record failure and optional next retry timestamp using expected_status guard."""

    def mark_cancelled(self, job_id: UUID) -> IngestionJobRecord:
        """Cancel a queued/failed job (e.g., for an archived document)."""


def _row_to_job(row: dict[str, Any]) -> IngestionJobRecord:
    return IngestionJobRecord(
        id=parse_uuid(row["id"]),
        document_id=parse_uuid(row["document_id"]),
        status=IngestionJobStatus(row["status"]),
        attempts=int(row["attempts"]),
        error_message=row.get("error_message"),
        next_retry_at=parse_optional_datetime(row.get("next_retry_at")),
        created_at=parse_datetime(row["created_at"]),
        updated_at=parse_datetime(row["updated_at"]),
    )


class SupabaseIngestionJobRepository:
    """Supabase PostgREST repository for public.ingestion_jobs (service-role)."""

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

    def create_queued(self, document_id: UUID) -> IngestionJobRecord:
        """Create a queued job; protected by uq_ingestion_jobs_active_document."""
        payload = {
            "document_id": str(document_id),
            "status": IngestionJobStatus.QUEUED.value,
            "attempts": 0,
        }
        try:
            resp = self._client.table("ingestion_jobs").insert(payload).execute()
        except Exception as exc:
            raise ConflictError("An active ingestion job already exists for this document.") from exc
        rows = resp.data or []
        if not rows:
            raise ConflictError("Could not enqueue ingestion job.")
        return _row_to_job(rows[0])

    def retry_failed_document(self, document_id: UUID) -> IngestionJobRecord:
        """Atomically transition failed document -> pending and enqueue a job via RPC."""
        try:
            resp = self._client.rpc(
                "retry_failed_document_ingestion",
                {"p_document_id": str(document_id)},
            ).execute()
        except Exception as exc:
            msg = str(exc)
            code = str(getattr(exc, "code", ""))
            if code == "P0002" or "not found" in msg.lower():
                raise NotFoundError("Document was not found.") from exc
            if code == "23505" or "active ingestion job" in msg.lower():
                raise ConflictError("An active ingestion job is already queued or processing.") from exc
            if code == "23514" or "archived" in msg.lower() or "only failed" in msg.lower():
                raise InvalidStateTransitionError("Document is not eligible for ingestion retry.") from exc
            raise
        data = resp.data
        if isinstance(data, list):
            if not data:
                raise ConflictError("Retry RPC returned no job data.")
            return _row_to_job(data[0])
        if isinstance(data, dict):
            return _row_to_job(data)
        raise ConflictError("Unexpected retry RPC response format.")

    def get_latest_for_document(self, document_id: UUID) -> IngestionJobRecord | None:
        """Return latest ingestion job for a document."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("ingestion_jobs")
                .select("*")
                .eq("document_id", str(document_id))
                .order("created_at", desc=True)
                .limit(1)
                .execute()
            ),
            operation_name="ingestion_jobs.get_latest_for_document",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        rows = resp.data or []
        return _row_to_job(rows[0]) if rows else None

    def get_active_for_document(self, document_id: UUID) -> IngestionJobRecord | None:
        """Return active queued/processing job if one exists."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("ingestion_jobs")
                .select("*")
                .eq("document_id", str(document_id))
                .in_(
                    "status",
                    [IngestionJobStatus.QUEUED.value, IngestionJobStatus.PROCESSING.value],
                )
                .limit(1)
                .execute()
            ),
            operation_name="ingestion_jobs.get_active_for_document",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        rows = resp.data or []
        return _row_to_job(rows[0]) if rows else None

    def list_claimable_candidates(
        self, now: datetime, limit: int = 10
    ) -> list[IngestionJobRecord]:
        """Fetch queued jobs or retry-ready failed jobs with non-null next_retry_at <= now."""
        now_iso = now.astimezone(timezone.utc).isoformat()
        queued_resp = execute_with_transport_retry(
            lambda: (
                self._client.table("ingestion_jobs")
                .select("*")
                .eq("status", IngestionJobStatus.QUEUED.value)
                .order("created_at", desc=False)
                .limit(limit)
                .execute()
            ),
            operation_name="ingestion_jobs.list_queued_candidates",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        retry_resp = execute_with_transport_retry(
            lambda: (
                self._client.table("ingestion_jobs")
                .select("*")
                .eq("status", IngestionJobStatus.FAILED.value)
                .lte("next_retry_at", now_iso)
                .order("next_retry_at", desc=False)
                .limit(limit)
                .execute()
            ),
            operation_name="ingestion_jobs.list_retry_candidates",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        combined = [_row_to_job(r) for r in (queued_resp.data or [])] + [
            _row_to_job(r) for r in (retry_resp.data or [])
        ]
        combined.sort(key=lambda item: item.created_at)
        return combined[:limit]

    def list_stale_processing_jobs(
        self, stale_before: datetime, limit: int = 10
    ) -> list[IngestionJobRecord]:
        """Find processing jobs whose lease expired (updated_at < stale_before)."""
        cutoff_iso = stale_before.astimezone(timezone.utc).isoformat()
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("ingestion_jobs")
                .select("*")
                .eq("status", IngestionJobStatus.PROCESSING.value)
                .lt("updated_at", cutoff_iso)
                .order("updated_at", desc=False)
                .limit(limit)
                .execute()
            ),
            operation_name="ingestion_jobs.list_stale_processing_jobs",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        return [_row_to_job(row) for row in (resp.data or [])]

    def try_claim_job(self, job: IngestionJobRecord) -> IngestionJobRecord | None:
        """Optimistically claim a job by matching both id and expected prior status."""
        if job.status not in {IngestionJobStatus.QUEUED, IngestionJobStatus.FAILED}:
            return None
        try:
            resp = execute_with_transport_retry(
                lambda: (
                    self._client.table("ingestion_jobs")
                    .update(
                        {
                            "status": IngestionJobStatus.PROCESSING.value,
                            "attempts": job.attempts + 1,
                            "error_message": None,
                            "next_retry_at": None,
                        }
                    )
                    .eq("id", str(job.id))
                    .eq("status", job.status.value)
                    .eq("attempts", job.attempts)
                    .execute()
                ),
                operation_name="ingestion_jobs.try_claim_job",
                max_retries=self._max_transport_retries,
                retry_exceptions=PRE_RESPONSE_TRANSPORT_EXCEPTIONS,
                sleep_fn=self._sleep_fn,
            )
        except Exception:
            # Includes uq_ingestion_jobs_active_document collisions if another job is active.
            return None
        rows = resp.data or []
        return _row_to_job(rows[0]) if rows else None

    def mark_succeeded(self, job_id: UUID) -> IngestionJobRecord:
        """Transition a processing job to succeeded."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("ingestion_jobs")
                .update(
                    {
                        "status": IngestionJobStatus.SUCCEEDED.value,
                        "error_message": None,
                        "next_retry_at": None,
                    }
                )
                .eq("id", str(job_id))
                .eq("status", IngestionJobStatus.PROCESSING.value)
                .execute()
            ),
            operation_name="ingestion_jobs.mark_succeeded",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        rows = resp.data or []
        if rows:
            return _row_to_job(rows[0])

        # Guard against a prior attempt committing before a dropped HTTP response.
        check_resp = execute_with_transport_retry(
            lambda: (
                self._client.table("ingestion_jobs")
                .select("*")
                .eq("id", str(job_id))
                .eq("status", IngestionJobStatus.SUCCEEDED.value)
                .limit(1)
                .execute()
            ),
            operation_name="ingestion_jobs.verify_succeeded",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        check_rows = check_resp.data or []
        if check_rows:
            return _row_to_job(check_rows[0])
        raise NotFoundError("Active processing job was not found.")

    def mark_failed(
        self,
        job_id: UUID,
        *,
        error_message: str,
        next_retry_at: datetime | None,
        expected_status: IngestionJobStatus = IngestionJobStatus.PROCESSING,
    ) -> IngestionJobRecord | None:
        """Mark a job failed with sanitized error message and optional retry schedule."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("ingestion_jobs")
                .update(
                    {
                        "status": IngestionJobStatus.FAILED.value,
                        "error_message": error_message,
                        "next_retry_at": next_retry_at.astimezone(timezone.utc).isoformat()
                        if next_retry_at is not None
                        else None,
                    }
                )
                .eq("id", str(job_id))
                .eq("status", expected_status.value)
                .execute()
            ),
            operation_name="ingestion_jobs.mark_failed",
            max_retries=self._max_transport_retries,
            retry_exceptions=PRE_RESPONSE_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        rows = resp.data or []
        return _row_to_job(rows[0]) if rows else None

    def mark_cancelled(self, job_id: UUID) -> IngestionJobRecord:
        """Cancel a queued or failed job."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("ingestion_jobs")
                .update(
                    {
                        "status": IngestionJobStatus.CANCELLED.value,
                        "next_retry_at": None,
                    }
                )
                .eq("id", str(job_id))
                .execute()
            ),
            operation_name="ingestion_jobs.mark_cancelled",
            max_retries=self._max_transport_retries,
            retry_exceptions=PRE_RESPONSE_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        rows = resp.data or []
        if not rows:
            raise NotFoundError("Ingestion job was not found.")
        return _row_to_job(rows[0])

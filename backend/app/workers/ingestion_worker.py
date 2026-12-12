"""Database-backed asynchronous document ingestion worker.

Uses `public.ingestion_jobs` as the job queue (no Redis required for MVP):
- Concurrency-safe optimistic job claiming (`try_claim_job`)
- Bounded exponential retries for transient storage/embedding/DB failures
- Immediate permanent failure for malformed/empty/scanned documents or missing config
- Stale `processing` lease recovery for interrupted workers
- Generates 1024-dim Voyage AI chunk embeddings and persists `embedding_model`
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import logging
import threading

from app.core.config import Settings, get_settings
from app.core.exceptions import EmbeddingError, ExtractionError, ServiceConfigurationError
from app.core.supabase import StorageBackend, SupabaseStorageService, build_service_role_client
from app.models.domain import DocumentStatus, IngestionJobRecord, IngestionJobStatus, PreparedChunk
from app.repositories.audit_logs import SupabaseAuditLogRepository
from app.repositories.chunks import DocumentChunkRepositoryProtocol, SupabaseDocumentChunkRepository
from app.repositories.documents import DocumentRepositoryProtocol, SupabaseDocumentRepository
from app.repositories.ingestion_jobs import (
    IngestionJobRepositoryProtocol,
    SupabaseIngestionJobRepository,
)
from app.services.audit import AuditService
from app.services.embeddings import (
    EmbeddingServiceProtocol,
    VoyageEmbeddingService,
    validate_embedding_vector,
)
from app.services.extraction import extract_and_chunk_document

logger = logging.getLogger(__name__)


def _sanitize_error_message(exc: Exception) -> str:
    """Return a concise, safe error message without sensitive payloads."""
    if isinstance(exc, (ExtractionError, EmbeddingError, ServiceConfigurationError)):
        return exc.detail[:500]
    return f"Ingestion error ({type(exc).__name__})."


class IngestionWorker:
    """Processes queued and retry-eligible document ingestion jobs."""

    def __init__(
        self,
        *,
        settings: Settings,
        documents_repo: DocumentRepositoryProtocol,
        chunks_repo: DocumentChunkRepositoryProtocol,
        jobs_repo: IngestionJobRepositoryProtocol,
        storage: StorageBackend,
        audit: AuditService,
        embedding_service: EmbeddingServiceProtocol | None = None,
    ) -> None:
        self._settings = settings
        self._documents = documents_repo
        self._chunks = chunks_repo
        self._jobs = jobs_repo
        self._storage = storage
        self._audit = audit
        self._embeddings = embedding_service

    def _compute_retry_time(self, attempts: int, now: datetime) -> datetime:
        base = self._settings.INGESTION_BASE_RETRY_SECONDS
        delay_seconds = min(base * (2 ** max(0, attempts - 1)), 3600)
        return now + timedelta(seconds=delay_seconds)

    def recover_stale_jobs(self, now: datetime | None = None) -> int:
        """Recover interrupted `processing` jobs whose lease has expired."""
        current_time = now or datetime.now(timezone.utc)
        cutoff = current_time - timedelta(
            seconds=self._settings.INGESTION_STALE_PROCESSING_SECONDS
        )
        stale_jobs = self._jobs.list_stale_processing_jobs(cutoff)
        recovered = 0

        for job in stale_jobs:
            can_retry = job.attempts < self._settings.INGESTION_MAX_ATTEMPTS
            next_retry = (
                self._compute_retry_time(job.attempts, current_time)
                if can_retry
                else None
            )
            updated_job = self._jobs.mark_failed(
                job.id,
                error_message="Processing interrupted or lease expired.",
                next_retry_at=next_retry,
                expected_status=IngestionJobStatus.PROCESSING,
            )
            if updated_job is None:
                continue

            recovered += 1
            doc = self._documents.get_by_id(job.document_id)
            if doc is not None and doc.status == DocumentStatus.PROCESSING:
                self._documents.update_status(doc.id, DocumentStatus.FAILED)
                self._audit.record(
                    actor_id=None,
                    action="document.status_changed",
                    resource_type="document",
                    resource_id=doc.id,
                    metadata={
                        "old_status": DocumentStatus.PROCESSING.value,
                        "new_status": DocumentStatus.FAILED.value,
                        "reason": "stale_job_recovered",
                        "ingestion_job_id": str(job.id),
                    },
                )
        return recovered

    def run_once(self, now: datetime | None = None) -> IngestionJobRecord | None:
        """Recover stale jobs, claim at most one eligible job, and process it."""
        current_time = now or datetime.now(timezone.utc)
        self.recover_stale_jobs(now=current_time)

        candidates = self._jobs.list_claimable_candidates(current_time)
        for candidate in candidates:
            doc = self._documents.get_by_id(candidate.document_id)
            if doc is None or doc.status == DocumentStatus.ARCHIVED:
                self._jobs.mark_cancelled(candidate.id)
                continue

            if candidate.attempts >= self._settings.INGESTION_MAX_ATTEMPTS:
                self._jobs.mark_failed(
                    candidate.id,
                    error_message=candidate.error_message or "Maximum retry attempts exhausted.",
                    next_retry_at=None,
                    expected_status=candidate.status,
                )
                if doc.status != DocumentStatus.FAILED:
                    self._documents.update_status(doc.id, DocumentStatus.FAILED)
                continue

            claimed = self._jobs.try_claim_job(candidate)
            if claimed is None:
                continue

            return self._process_claimed_job(claimed, current_time)

        return None

    def _process_claimed_job(
        self, job: IngestionJobRecord, now: datetime
    ) -> IngestionJobRecord:
        doc = self._documents.get_by_id(job.document_id)
        if doc is None or doc.status == DocumentStatus.ARCHIVED:
            return self._jobs.mark_cancelled(job.id)

        if doc.status in {DocumentStatus.PENDING, DocumentStatus.FAILED}:
            doc = self._documents.update_status(doc.id, DocumentStatus.PROCESSING)

        try:
            file_bytes = self._storage.download(doc.storage_path)
            prepared_chunks = extract_and_chunk_document(
                file_bytes,
                doc.mime_type,
                chunk_size=self._settings.CHUNK_SIZE_CHARS,
                chunk_overlap=self._settings.CHUNK_OVERLAP_CHARS,
                docx_max_uncompressed_bytes=self._settings.DOCX_MAX_UNCOMPRESSED_BYTES,
                docx_max_member_bytes=self._settings.DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES,
                docx_max_compression_ratio=self._settings.DOCX_MAX_COMPRESSION_RATIO,
                docx_max_entries=self._settings.DOCX_MAX_ARCHIVE_ENTRIES,
            )

            pre_embed_doc = self._documents.get_by_id(doc.id)
            if pre_embed_doc is None or pre_embed_doc.status == DocumentStatus.ARCHIVED:
                return self._jobs.mark_cancelled(job.id)

            if self._embeddings is None:
                raise ServiceConfigurationError(
                    "Embedding service is not configured for ingestion."
                )

            vectors = self._embeddings.embed_documents(
                [chunk.chunk_text for chunk in prepared_chunks]
            )
            if len(vectors) != len(prepared_chunks):
                raise EmbeddingError(
                    f"Embedding count mismatch: expected {len(prepared_chunks)}, got {len(vectors)}."
                )
            expected_dim = self._embeddings.dimension
            model_name = self._embeddings.model_name
            if not model_name or not model_name.strip():
                raise ServiceConfigurationError("Embedding model name must not be blank.")

            embedded_chunks: list[PreparedChunk] = [
                replace(
                    chunk,
                    embedding=validate_embedding_vector(vector, expected_dim),
                    embedding_model=model_name,
                )
                for chunk, vector in zip(prepared_chunks, vectors)
            ]

            pre_write_doc = self._documents.get_by_id(doc.id)
            if pre_write_doc is None or pre_write_doc.status == DocumentStatus.ARCHIVED:
                return self._jobs.mark_cancelled(job.id)

            self._chunks.replace_for_document(
                doc.id,
                embedded_chunks,
                batch_size=self._settings.CHUNK_INSERT_BATCH_SIZE,
            )

            latest_doc = self._documents.get_by_id(doc.id)
            if latest_doc is None or latest_doc.status == DocumentStatus.ARCHIVED:
                return self._jobs.mark_cancelled(job.id)

            self._documents.update_status(doc.id, DocumentStatus.READY)
            succeeded_job = self._jobs.mark_succeeded(job.id)
            self._audit.record(
                actor_id=None,
                action="document.status_changed",
                resource_type="document",
                resource_id=doc.id,
                metadata={
                    "old_status": DocumentStatus.PROCESSING.value,
                    "new_status": DocumentStatus.READY.value,
                    "chunk_count": len(embedded_chunks),
                    "embedding_model": model_name,
                    "ingestion_job_id": str(job.id),
                },
            )
            return succeeded_job

        except (ExtractionError, ServiceConfigurationError) as exc:
            error_msg = _sanitize_error_message(exc)
            failed_job = self._jobs.mark_failed(
                job.id,
                error_message=error_msg,
                next_retry_at=None,
                expected_status=IngestionJobStatus.PROCESSING,
            )
            self._transition_doc_to_failed(doc.id, job.id, retryable=False)
            return failed_job or job

        except Exception as exc:
            error_msg = _sanitize_error_message(exc)
            can_retry = job.attempts < self._settings.INGESTION_MAX_ATTEMPTS
            next_retry = self._compute_retry_time(job.attempts, now) if can_retry else None
            failed_job = self._jobs.mark_failed(
                job.id,
                error_message=error_msg,
                next_retry_at=next_retry,
                expected_status=IngestionJobStatus.PROCESSING,
            )
            self._transition_doc_to_failed(doc.id, job.id, retryable=can_retry)
            return failed_job or job

    def _transition_doc_to_failed(
        self, document_id, job_id, *, retryable: bool
    ) -> None:
        latest = self._documents.get_by_id(document_id)
        if latest is None or latest.status == DocumentStatus.ARCHIVED:
            return
        if latest.status != DocumentStatus.FAILED:
            self._documents.update_status(document_id, DocumentStatus.FAILED)
        self._audit.record(
            actor_id=None,
            action="document.status_changed",
            resource_type="document",
            resource_id=document_id,
            metadata={
                "old_status": latest.status.value,
                "new_status": DocumentStatus.FAILED.value,
                "retryable": retryable,
                "ingestion_job_id": str(job_id),
            },
        )

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        """Poll `ingestion_jobs` continuously until `stop_event` is set."""
        stopper = stop_event or threading.Event()
        while not stopper.is_set():
            try:
                processed = self.run_once()
                if processed is None:
                    stopper.wait(self._settings.INGESTION_POLL_INTERVAL_SECONDS)
            except Exception as exc:
                logger.warning("Ingestion worker loop error (%s); sleeping.", type(exc).__name__)
                stopper.wait(self._settings.INGESTION_POLL_INTERVAL_SECONDS)


def build_default_worker(settings: Settings | None = None) -> IngestionWorker:
    """Construct an IngestionWorker wired to Supabase and Voyage AI services."""
    cfg = settings or get_settings()
    client = build_service_role_client(cfg)
    return IngestionWorker(
        settings=cfg,
        documents_repo=SupabaseDocumentRepository(client),
        chunks_repo=SupabaseDocumentChunkRepository(client),
        jobs_repo=SupabaseIngestionJobRepository(client),
        storage=SupabaseStorageService(client, cfg.SUPABASE_STORAGE_BUCKET),
        audit=AuditService(SupabaseAuditLogRepository(client)),
        embedding_service=VoyageEmbeddingService(cfg),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_default_worker().run_forever()

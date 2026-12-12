"""Shared in-memory fakes and test fixtures (no external Supabase calls)."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID, uuid4

from app.core.config import Settings
from app.core.exceptions import AppError, ConflictError, NotFoundError
from app.models.domain import (
    AuditLogEntry,
    DocumentChunkRecord,
    DocumentPermissionRecord,
    DocumentRecord,
    DocumentStatus,
    IngestionJobRecord,
    IngestionJobStatus,
    PermissionLevel,
    PreparedChunk,
    UserProfile,
    UserRole,
)


class InMemoryStorage:
    """In-memory fake implementing StorageBackend with failure-injection hooks."""

    def __init__(
        self,
        *,
        fail_upload: bool = False,
        fail_download: bool = False,
        fail_delete: bool = False,
        fail_signed_url: bool = False,
    ) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.fail_upload = fail_upload
        self.fail_download = fail_download
        self.fail_delete = fail_delete
        self.fail_signed_url = fail_signed_url

    def upload(self, path: str, data: bytes, content_type: str) -> None:
        if self.fail_upload:
            raise AppError("Simulated storage upload failure.", status_code=502)
        self.objects[path] = (data, content_type)

    def download(self, path: str) -> bytes:
        if self.fail_download:
            raise RuntimeError("Simulated storage download failure")
        if path not in self.objects:
            raise FileNotFoundError(path)
        return self.objects[path][0]

    def delete(self, path: str) -> None:
        if self.fail_delete:
            raise AppError("Simulated storage delete failure.", status_code=502)
        # Idempotent when object is already absent.
        self.objects.pop(path, None)

    def create_signed_url(self, path: str, expires_in: int) -> str:
        if self.fail_signed_url:
            raise AppError("Simulated signed URL failure.", status_code=502)
        return f"https://storage.example.test/object/sign/pharma-documents/{path}?token=signed&expires={expires_in}"


class InMemoryProfileRepo:
    """In-memory fake implementing ProfileRepositoryProtocol."""

    def __init__(self, profiles: list[UserProfile] | None = None) -> None:
        self.items: dict[UUID, UserProfile] = {p.id: p for p in (profiles or [])}

    def get_by_id(self, user_id: UUID) -> UserProfile | None:
        return self.items.get(user_id)

    def list_all(self) -> list[UserProfile]:
        return list(self.items.values())

    def update_role(self, user_id: UUID, role: UserRole) -> UserProfile:
        existing = self.items.get(user_id)
        if existing is None:
            raise NotFoundError("Target user profile was not found.")
        updated = UserProfile(
            id=existing.id,
            full_name=existing.full_name,
            role=role,
            created_at=existing.created_at,
            updated_at=datetime.now(timezone.utc),
        )
        self.items[user_id] = updated
        return updated

    def count_admins(self) -> int:
        return sum(1 for p in self.items.values() if p.role == UserRole.ADMIN)


class InMemoryDocumentRepo:
    """In-memory fake implementing DocumentRepositoryProtocol."""

    def __init__(self) -> None:
        self.items: dict[UUID, DocumentRecord] = {}
        self.fail_on_create: bool = False
        self.fail_on_delete: bool = False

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
        if self.fail_on_create:
            raise RuntimeError("Simulated DB error")
        now = datetime.now(timezone.utc)
        rec = DocumentRecord(
            id=document_id,
            owner_id=owner_id,
            title=title,
            original_filename=original_filename,
            storage_path=storage_path,
            mime_type=mime_type,
            file_size=file_size,
            status=DocumentStatus.PENDING,
            created_at=now,
            updated_at=now,
        )
        self.items[document_id] = rec
        return rec

    def get_by_id(self, document_id: UUID) -> DocumentRecord | None:
        return self.items.get(document_id)

    def list_all(self) -> list[DocumentRecord]:
        return sorted(self.items.values(), key=lambda d: d.created_at, reverse=True)

    def list_accessible_by_ids(
        self, user_id: UUID, shared_document_ids: list[UUID]
    ) -> list[DocumentRecord]:
        shared = set(shared_document_ids)
        docs = [d for d in self.items.values() if d.owner_id == user_id or d.id in shared]
        return sorted(docs, key=lambda d: d.created_at, reverse=True)

    def update_title(self, document_id: UUID, title: str) -> DocumentRecord:
        existing = self.items.get(document_id)
        if existing is None:
            raise NotFoundError("Document was not found.")
        updated = DocumentRecord(
            id=existing.id,
            owner_id=existing.owner_id,
            title=title,
            original_filename=existing.original_filename,
            storage_path=existing.storage_path,
            mime_type=existing.mime_type,
            file_size=existing.file_size,
            status=existing.status,
            created_at=existing.created_at,
            updated_at=datetime.now(timezone.utc),
        )
        self.items[document_id] = updated
        return updated

    def update_status(self, document_id: UUID, status: DocumentStatus) -> DocumentRecord:
        existing = self.items.get(document_id)
        if existing is None:
            raise NotFoundError("Document was not found.")
        updated = DocumentRecord(
            id=existing.id,
            owner_id=existing.owner_id,
            title=existing.title,
            original_filename=existing.original_filename,
            storage_path=existing.storage_path,
            mime_type=existing.mime_type,
            file_size=existing.file_size,
            status=status,
            created_at=existing.created_at,
            updated_at=datetime.now(timezone.utc),
        )
        self.items[document_id] = updated
        return updated

    def delete_by_id(self, document_id: UUID) -> None:
        if self.fail_on_delete:
            raise RuntimeError("Simulated DB delete failure")
        if document_id not in self.items:
            raise NotFoundError("Document was not found.")
        del self.items[document_id]


class InMemoryPermissionRepo:
    """In-memory fake implementing DocumentPermissionRepositoryProtocol."""

    def __init__(self) -> None:
        self.items: dict[tuple[UUID, UUID], DocumentPermissionRecord] = {}

    def get_for_user_and_document(
        self, document_id: UUID, user_id: UUID
    ) -> DocumentPermissionRecord | None:
        return self.items.get((document_id, user_id))

    def list_shared_document_ids_for_user(self, user_id: UUID) -> list[UUID]:
        return [doc_id for (doc_id, uid) in self.items if uid == user_id]

    def list_for_document(self, document_id: UUID) -> list[DocumentPermissionRecord]:
        return [p for (doc_id, _), p in self.items.items() if doc_id == document_id]

    def create(
        self,
        *,
        document_id: UUID,
        user_id: UUID,
        granted_by: UUID,
        permission_level: PermissionLevel,
    ) -> DocumentPermissionRecord:
        if (document_id, user_id) in self.items:
            raise ConflictError("Duplicate permission.")
        rec = DocumentPermissionRecord(
            id=uuid4(),
            document_id=document_id,
            user_id=user_id,
            granted_by=granted_by,
            permission_level=permission_level,
            created_at=datetime.now(timezone.utc),
        )
        self.items[(document_id, user_id)] = rec
        return rec

    def update_level(
        self,
        *,
        document_id: UUID,
        user_id: UUID,
        permission_level: PermissionLevel,
    ) -> DocumentPermissionRecord:
        existing = self.items.get((document_id, user_id))
        if existing is None:
            raise NotFoundError("Permission grant was not found.")
        updated = DocumentPermissionRecord(
            id=existing.id,
            document_id=existing.document_id,
            user_id=existing.user_id,
            granted_by=existing.granted_by,
            permission_level=permission_level,
            created_at=existing.created_at,
        )
        self.items[(document_id, user_id)] = updated
        return updated

    def delete_for_user_and_document(self, document_id: UUID, user_id: UUID) -> None:
        if (document_id, user_id) not in self.items:
            raise NotFoundError("Permission grant was not found.")
        del self.items[(document_id, user_id)]


class InMemoryChunkRepo:
    """In-memory fake implementing DocumentChunkRepositoryProtocol."""

    def __init__(self) -> None:
        self.items: dict[UUID, list[DocumentChunkRecord]] = {}
        self.fail_on_insert: bool = False

    def replace_for_document(
        self, document_id: UUID, chunks: list[PreparedChunk], *, batch_size: int = 500
    ) -> list[DocumentChunkRecord]:
        _ = batch_size
        if self.fail_on_insert:
            raise RuntimeError("Simulated chunk insert failure")
        now = datetime.now(timezone.utc)
        records = [
            DocumentChunkRecord(
                id=uuid4(),
                document_id=document_id,
                chunk_index=c.chunk_index,
                chunk_text=c.chunk_text,
                page_number=c.page_number,
                section=c.section,
                paragraph_start=c.paragraph_start,
                paragraph_end=c.paragraph_end,
                embedding_model=None,
                created_at=now,
            )
            for c in chunks
        ]
        self.items[document_id] = records
        return records

    def list_for_document(self, document_id: UUID) -> list[DocumentChunkRecord]:
        return list(self.items.get(document_id, []))


class InMemoryJobRepo:
    """In-memory fake implementing IngestionJobRepositoryProtocol."""

    def __init__(self) -> None:
        self.items: dict[UUID, IngestionJobRecord] = {}
        self.fail_on_create_queued: bool = False

    def create_queued(self, document_id: UUID) -> IngestionJobRecord:
        if self.fail_on_create_queued:
            raise RuntimeError("Simulated job enqueue failure")
        if self.get_active_for_document(document_id) is not None:
            raise ConflictError("Active job already exists.")
        now = datetime.now(timezone.utc)
        job = IngestionJobRecord(
            id=uuid4(),
            document_id=document_id,
            status=IngestionJobStatus.QUEUED,
            attempts=0,
            error_message=None,
            next_retry_at=None,
            created_at=now,
            updated_at=now,
        )
        self.items[job.id] = job
        return job

    def get_latest_for_document(self, document_id: UUID) -> IngestionJobRecord | None:
        jobs = [j for j in self.items.values() if j.document_id == document_id]
        if not jobs:
            return None
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[0]

    def get_active_for_document(self, document_id: UUID) -> IngestionJobRecord | None:
        for job in self.items.values():
            if job.document_id == document_id and job.status in {
                IngestionJobStatus.QUEUED,
                IngestionJobStatus.PROCESSING,
            }:
                return job
        return None

    def list_claimable_candidates(
        self, now: datetime, limit: int = 10
    ) -> list[IngestionJobRecord]:
        candidates = [
            j
            for j in self.items.values()
            if j.status == IngestionJobStatus.QUEUED
            or (
                j.status == IngestionJobStatus.FAILED
                and j.next_retry_at is not None
                and j.next_retry_at <= now
            )
        ]
        candidates.sort(key=lambda j: j.created_at)
        return candidates[:limit]

    def list_stale_processing_jobs(
        self, stale_before: datetime, limit: int = 10
    ) -> list[IngestionJobRecord]:
        stale = [
            j
            for j in self.items.values()
            if j.status == IngestionJobStatus.PROCESSING and j.updated_at < stale_before
        ]
        stale.sort(key=lambda j: j.updated_at)
        return stale[:limit]

    def try_claim_job(self, job: IngestionJobRecord) -> IngestionJobRecord | None:
        current = self.items.get(job.id)
        if current is None or current.status != job.status or current.attempts != job.attempts:
            return None
        if current.status not in {IngestionJobStatus.QUEUED, IngestionJobStatus.FAILED}:
            return None
        active = self.get_active_for_document(current.document_id)
        if active is not None and active.id != current.id:
            return None
        claimed = IngestionJobRecord(
            id=current.id,
            document_id=current.document_id,
            status=IngestionJobStatus.PROCESSING,
            attempts=current.attempts + 1,
            error_message=None,
            next_retry_at=None,
            created_at=current.created_at,
            updated_at=datetime.now(timezone.utc),
        )
        self.items[current.id] = claimed
        return claimed

    def mark_succeeded(self, job_id: UUID) -> IngestionJobRecord:
        current = self.items.get(job_id)
        if current is None or current.status != IngestionJobStatus.PROCESSING:
            raise NotFoundError("Active job not found.")
        done = IngestionJobRecord(
            id=current.id,
            document_id=current.document_id,
            status=IngestionJobStatus.SUCCEEDED,
            attempts=current.attempts,
            error_message=None,
            next_retry_at=None,
            created_at=current.created_at,
            updated_at=datetime.now(timezone.utc),
        )
        self.items[job_id] = done
        return done

    def mark_failed(
        self,
        job_id: UUID,
        *,
        error_message: str,
        next_retry_at: datetime | None,
        expected_status: IngestionJobStatus = IngestionJobStatus.PROCESSING,
    ) -> IngestionJobRecord | None:
        current = self.items.get(job_id)
        if current is None or current.status != expected_status:
            return None
        failed = IngestionJobRecord(
            id=current.id,
            document_id=current.document_id,
            status=IngestionJobStatus.FAILED,
            attempts=current.attempts,
            error_message=error_message,
            next_retry_at=next_retry_at,
            created_at=current.created_at,
            updated_at=datetime.now(timezone.utc),
        )
        self.items[job_id] = failed
        return failed

    def mark_cancelled(self, job_id: UUID) -> IngestionJobRecord:
        current = self.items.get(job_id)
        if current is None:
            raise NotFoundError("Job not found.")
        cancelled = IngestionJobRecord(
            id=current.id,
            document_id=current.document_id,
            status=IngestionJobStatus.CANCELLED,
            attempts=current.attempts,
            error_message=current.error_message,
            next_retry_at=None,
            created_at=current.created_at,
            updated_at=datetime.now(timezone.utc),
        )
        self.items[job_id] = cancelled
        return cancelled


class InMemoryAuditRepo:
    """In-memory fake implementing AuditLogRepositoryProtocol."""

    def __init__(self) -> None:
        self.entries: list[AuditLogEntry] = []
        self.fail_on_append: bool = False
        self.fail_on_action: str | None = None

    def append(self, entry: AuditLogEntry) -> None:
        if self.fail_on_append or (
            self.fail_on_action is not None and entry.action == self.fail_on_action
        ):
            raise RuntimeError("Simulated audit persistence failure")
        self.entries.append(entry)


def make_test_settings() -> Settings:
    """Create isolated Settings instance with test values (no .env file read)."""
    return Settings(
        _env_file=None,
        APP_ENV="test",
        SUPABASE_URL="https://test-project.supabase.co",
        SUPABASE_ANON_KEY="test_anon_key",
        SUPABASE_SERVICE_ROLE_KEY="test_service_role_key",
        SUPABASE_JWT_SECRET="test_hs256_jwt_secret_for_unit_tests_only",
        MAX_UPLOAD_SIZE_BYTES=1024 * 1024,
        DOCX_MAX_UNCOMPRESSED_BYTES=2 * 1024 * 1024,
        DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES=1024 * 1024,
        DOCX_MAX_COMPRESSION_RATIO=50.0,
        DOCX_MAX_ARCHIVE_ENTRIES=200,
        CHUNK_SIZE_CHARS=300,
        CHUNK_OVERLAP_CHARS=50,
        CHUNK_INSERT_BATCH_SIZE=500,
        INGESTION_MAX_ATTEMPTS=3,
        INGESTION_BASE_RETRY_SECONDS=30,
        INGESTION_STALE_PROCESSING_SECONDS=600,
    )

"""Document lifecycle, validation, private storage, sharing, and job retry service."""

from __future__ import annotations

import logging
from pathlib import PurePosixPath
import re
from uuid import UUID, uuid4

from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    AuthorizationError,
    ConflictError,
    InvalidStateTransitionError,
    NotFoundError,
    ValidationError,
)
from app.core.supabase import StorageBackend
from app.models.domain import (
    ALLOWED_DOCUMENT_STATUS_TRANSITIONS,
    DocumentPermissionRecord,
    DocumentRecord,
    DocumentStatus,
    IngestionJobRecord,
    IngestionJobStatus,
    PermissionLevel,
    UserProfile,
    UserRole,
)
from app.repositories.documents import DocumentRepositoryProtocol
from app.repositories.ingestion_jobs import IngestionJobRepositoryProtocol
from app.repositories.permissions import DocumentPermissionRepositoryProtocol
from app.repositories.profiles import ProfileRepositoryProtocol
from app.services.audit import AuditService
from app.services.extraction import (
    DOCX_MIME_TYPE,
    PDF_MIME_TYPE,
    DEFAULT_DOCX_MAX_ARCHIVE_ENTRIES,
    DEFAULT_DOCX_MAX_COMPRESSION_RATIO,
    DEFAULT_DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES,
    DEFAULT_DOCX_MAX_UNCOMPRESSED_BYTES,
    validate_docx_archive,
)

ALLOWED_EXTENSION_MIME_MAP: dict[str, str] = {
    ".pdf": PDF_MIME_TYPE,
    ".docx": DOCX_MIME_TYPE,
}

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
logger = logging.getLogger(__name__)


def _sanitize_filename(filename: str) -> str:
    leaf = PurePosixPath(filename.replace("\\", "/")).name.strip()
    if not leaf:
        raise ValidationError("Uploaded filename is required.")
    sanitized = _SAFE_FILENAME_RE.sub("_", leaf).strip("._")
    if not sanitized:
        raise ValidationError("Uploaded filename contains no valid characters.")
    return sanitized[:180]


def validate_upload_file(
    *,
    filename: str | None,
    content_type: str | None,
    data: bytes,
    max_size_bytes: int,
    docx_max_uncompressed_bytes: int = DEFAULT_DOCX_MAX_UNCOMPRESSED_BYTES,
    docx_max_member_bytes: int = DEFAULT_DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES,
    docx_max_compression_ratio: float = DEFAULT_DOCX_MAX_COMPRESSION_RATIO,
    docx_max_entries: int = DEFAULT_DOCX_MAX_ARCHIVE_ENTRIES,
) -> tuple[str, str, str]:
    """Validate upload filename, MIME type, file size, and binary file signature.

    Returns `(safe_original_filename, derived_title, canonical_mime_type)`.
    """
    if not filename or not filename.strip():
        raise ValidationError("Uploaded filename is required.")

    leaf_name = PurePosixPath(filename.replace("\\", "/")).name.strip()
    suffix = PurePosixPath(leaf_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSION_MIME_MAP:
        raise ValidationError("Only .pdf and .docx files are supported.")

    expected_mime = ALLOWED_EXTENSION_MIME_MAP[suffix]
    normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
    if normalized_content_type and normalized_content_type != expected_mime:
        raise ValidationError(
            f"Content-Type '{normalized_content_type}' does not match file extension '{suffix}'."
        )

    file_size = len(data)
    if file_size == 0:
        raise ValidationError("Uploaded file must not be empty.")
    if file_size > max_size_bytes:
        raise ValidationError(
            f"Uploaded file exceeds maximum allowed size of {max_size_bytes} bytes."
        )

    if expected_mime == PDF_MIME_TYPE:
        if not data.lstrip().startswith(b"%PDF-"):
            raise ValidationError("Malformed PDF upload: missing %PDF- header.")
    else:
        try:
            validate_docx_archive(
                data,
                max_uncompressed_bytes=docx_max_uncompressed_bytes,
                max_member_bytes=docx_max_member_bytes,
                max_compression_ratio=docx_max_compression_ratio,
                max_entries=docx_max_entries,
            )
        except Exception as exc:
            raise ValidationError(str(exc)) from exc

    safe_name = _sanitize_filename(leaf_name)
    stem = PurePosixPath(leaf_name).stem.strip() or safe_name
    return leaf_name[:255], stem[:255], expected_mime


def validate_status_transition(current: DocumentStatus, target: DocumentStatus) -> None:
    """Enforce the PostgreSQL document status state machine."""
    if current == target:
        return
    allowed = ALLOWED_DOCUMENT_STATUS_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise InvalidStateTransitionError(
            f"Cannot transition document status from '{current.value}' to '{target.value}'."
        )


class DocumentService:
    """Coordinates document authorization, private storage, sharing, and audit logs."""

    def __init__(
        self,
        *,
        settings: Settings,
        documents_repo: DocumentRepositoryProtocol,
        permissions_repo: DocumentPermissionRepositoryProtocol,
        jobs_repo: IngestionJobRepositoryProtocol,
        profiles_repo: ProfileRepositoryProtocol,
        storage: StorageBackend,
        audit: AuditService,
    ) -> None:
        self._settings = settings
        self._documents = documents_repo
        self._permissions = permissions_repo
        self._jobs = jobs_repo
        self._profiles = profiles_repo
        self._storage = storage
        self._audit = audit

    @property
    def max_upload_size_bytes(self) -> int:
        """Return configured maximum upload size in bytes."""
        return self._settings.MAX_UPLOAD_SIZE_BYTES

    def _get_document_or_404(self, document_id: UUID) -> DocumentRecord:
        doc = self._documents.get_by_id(document_id)
        if doc is None:
            raise NotFoundError("Document was not found.")
        return doc

    def _require_read_access(
        self, doc: DocumentRecord, actor: UserProfile, *, conceal_existence: bool = False
    ) -> None:
        if actor.role == UserRole.ADMIN or doc.owner_id == actor.id:
            return
        perm = self._permissions.get_for_user_and_document(doc.id, actor.id)
        if perm is not None:
            return
        self._audit.record(
            actor_id=actor.id,
            action="auth.forbidden",
            resource_type="document",
            resource_id=doc.id,
            metadata={"reason": "read_access_denied"},
        )
        if conceal_existence:
            raise NotFoundError("Document was not found.")
        raise AuthorizationError("You do not have access to this document.")

    def _require_write_access(self, doc: DocumentRecord, actor: UserProfile) -> None:
        if actor.role == UserRole.ADMIN or doc.owner_id == actor.id:
            return
        perm = self._permissions.get_for_user_and_document(doc.id, actor.id)
        if perm is not None and perm.permission_level in {
            PermissionLevel.WRITE,
            PermissionLevel.ADMIN,
        }:
            return
        self._audit.record(
            actor_id=actor.id,
            action="auth.forbidden",
            resource_type="document",
            resource_id=doc.id,
            metadata={"reason": "write_access_denied"},
        )
        raise AuthorizationError("You do not have permission to modify this document.")

    def _require_owner_or_admin(
        self, doc: DocumentRecord, actor: UserProfile, action_label: str
    ) -> None:
        if actor.role == UserRole.ADMIN or doc.owner_id == actor.id:
            return
        self._audit.record(
            actor_id=actor.id,
            action="auth.forbidden",
            resource_type="document",
            resource_id=doc.id,
            metadata={"reason": f"{action_label}_requires_owner_or_admin"},
        )
        raise AuthorizationError("Only the document owner or an admin can perform this action.")

    def upload_document(
        self,
        *,
        actor: UserProfile,
        filename: str | None,
        content_type: str | None,
        data: bytes,
        title: str | None = None,
    ) -> DocumentRecord:
        """Validate upload, write to private storage, create DB rows, and audit."""
        original_filename, default_title, mime_type = validate_upload_file(
            filename=filename,
            content_type=content_type,
            data=data,
            max_size_bytes=self._settings.MAX_UPLOAD_SIZE_BYTES,
            docx_max_uncompressed_bytes=self._settings.DOCX_MAX_UNCOMPRESSED_BYTES,
            docx_max_member_bytes=self._settings.DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES,
            docx_max_compression_ratio=self._settings.DOCX_MAX_COMPRESSION_RATIO,
            docx_max_entries=self._settings.DOCX_MAX_ARCHIVE_ENTRIES,
        )
        final_title = title.strip() if title and title.strip() else default_title
        if not final_title:
            raise ValidationError("Document title must not be empty.")

        doc_id = uuid4()
        safe_leaf = _sanitize_filename(original_filename)
        storage_path = f"{actor.id}/{doc_id}/{safe_leaf}"

        self._storage.upload(storage_path, data, mime_type)
        doc: DocumentRecord | None = None
        try:
            doc = self._documents.create(
                document_id=doc_id,
                owner_id=actor.id,
                title=final_title,
                original_filename=original_filename,
                storage_path=storage_path,
                mime_type=mime_type,
                file_size=len(data),
            )
            job = self._jobs.create_queued(doc.id)
            self._audit.record(
                actor_id=actor.id,
                action="document.uploaded",
                resource_type="document",
                resource_id=doc.id,
                metadata={
                    "mime_type": mime_type,
                    "file_size": len(data),
                    "ingestion_job_id": str(job.id),
                },
            )
        except Exception:
            if doc is not None:
                try:
                    self._documents.delete_by_id(doc.id)
                except Exception:
                    logger.exception("Failed compensating DB delete during upload rollback.")
            try:
                self._storage.delete(storage_path)
            except Exception:
                logger.exception("Failed compensating storage delete during upload rollback.")
            raise

        return doc

    def list_documents(self, actor: UserProfile) -> list[DocumentRecord]:
        """List all documents for admins, or owned/shared documents for employees."""
        if actor.role == UserRole.ADMIN:
            return self._documents.list_all()
        shared_ids = self._permissions.list_shared_document_ids_for_user(actor.id)
        return self._documents.list_accessible_by_ids(actor.id, shared_ids)

    def get_document(self, document_id: UUID, actor: UserProfile) -> DocumentRecord:
        """Fetch document metadata if authorized (404 conceals existence from outsiders)."""
        doc = self._get_document_or_404(document_id)
        self._require_read_access(doc, actor, conceal_existence=True)
        return doc

    def update_title(
        self, document_id: UUID, title: str, actor: UserProfile
    ) -> DocumentRecord:
        """Update document title for owner, write/admin collaborator, or system admin."""
        doc = self._get_document_or_404(document_id)
        self._require_write_access(doc, actor)
        cleaned = title.strip()
        if not cleaned:
            raise ValidationError("Title must not be blank.")

        updated = self._documents.update_title(doc.id, cleaned)
        self._audit.record(
            actor_id=actor.id,
            action="document.metadata_updated",
            resource_type="document",
            resource_id=doc.id,
            metadata={"updated_fields": ["title"]},
        )
        return updated

    def create_download_url(
        self, document_id: UUID, actor: UserProfile
    ) -> tuple[str, int]:
        """Issue a short-lived signed download URL from private storage."""
        doc = self._get_document_or_404(document_id)
        self._require_read_access(doc, actor, conceal_existence=True)
        expires_in = self._settings.SUPABASE_SIGNED_URL_EXPIRES_SECONDS
        signed_url = self._storage.create_signed_url(doc.storage_path, expires_in)
        self._audit.record(
            actor_id=actor.id,
            action="document.signed_url_issued",
            resource_type="document",
            resource_id=doc.id,
            metadata={"expires_in": expires_in},
        )
        return signed_url, expires_in

    def archive_document(self, document_id: UUID, actor: UserProfile) -> DocumentRecord:
        """Archive a document (owner or admin only)."""
        doc = self._get_document_or_404(document_id)
        self._require_owner_or_admin(doc, actor, "archive")
        if doc.status == DocumentStatus.ARCHIVED:
            return doc
        validate_status_transition(doc.status, DocumentStatus.ARCHIVED)

        active_job = self._jobs.get_active_for_document(doc.id)
        if active_job is not None and active_job.status == IngestionJobStatus.QUEUED:
            self._jobs.mark_cancelled(active_job.id)

        updated = self._documents.update_status(doc.id, DocumentStatus.ARCHIVED)
        self._audit.record(
            actor_id=actor.id,
            action="document.archived",
            resource_type="document",
            resource_id=doc.id,
            metadata={"previous_status": doc.status.value},
        )
        return updated

    def delete_document(self, document_id: UUID, actor: UserProfile) -> None:
        """Archive-first, retryable deletion saga for storage + database + audit."""
        doc = self._get_document_or_404(document_id)
        self._require_owner_or_admin(doc, actor, "delete")

        previous_status = doc.status
        if doc.status != DocumentStatus.ARCHIVED:
            validate_status_transition(doc.status, DocumentStatus.ARCHIVED)
            active_job = self._jobs.get_active_for_document(doc.id)
            if active_job is not None and active_job.status == IngestionJobStatus.QUEUED:
                self._jobs.mark_cancelled(active_job.id)
            self._documents.update_status(doc.id, DocumentStatus.ARCHIVED)

        self._audit.record(
            actor_id=actor.id,
            action="document.delete_requested",
            resource_type="document",
            resource_id=doc.id,
            metadata={"previous_status": previous_status.value},
        )

        try:
            self._storage.delete(doc.storage_path)
        except Exception as exc:
            self._audit.record(
                actor_id=actor.id,
                action="document.delete_failed",
                resource_type="document",
                resource_id=doc.id,
                metadata={"stage": "storage_delete", "document_status": DocumentStatus.ARCHIVED.value},
            )
            if isinstance(exc, AppError):
                raise AppError(
                    "Failed to remove document from storage; document remains archived for retry.",
                    status_code=exc.status_code,
                ) from exc
            raise AppError(
                "Failed to remove document from storage; document remains archived for retry.",
                status_code=502,
            ) from exc

        try:
            self._documents.delete_by_id(doc.id)
        except Exception as exc:
            self._audit.record(
                actor_id=actor.id,
                action="document.delete_failed",
                resource_type="document",
                resource_id=doc.id,
                metadata={"stage": "db_delete", "storage_deleted": True},
            )
            raise AppError(
                "Failed to delete document record after storage cleanup; retry deletion.",
                status_code=500,
            ) from exc

        self._audit.record(
            actor_id=actor.id,
            action="document.deleted",
            resource_type="document",
            resource_id=doc.id,
            metadata={"previous_status": previous_status.value, "storage_deleted": True},
        )

    def list_permissions(
        self, document_id: UUID, actor: UserProfile
    ) -> list[DocumentPermissionRecord]:
        """List explicit permissions on a document (owner or admin only)."""
        doc = self._get_document_or_404(document_id)
        self._require_owner_or_admin(doc, actor, "list_permissions")
        return self._permissions.list_for_document(doc.id)

    def grant_permission(
        self,
        *,
        document_id: UUID,
        target_user_id: UUID,
        permission_level: PermissionLevel,
        actor: UserProfile,
    ) -> DocumentPermissionRecord:
        """Grant explicit document sharing (owner or admin only; no self/owner grants)."""
        doc = self._get_document_or_404(document_id)
        self._require_owner_or_admin(doc, actor, "grant_permission")

        if target_user_id == actor.id:
            raise ValidationError("Users cannot grant document permissions to themselves.")
        if target_user_id == doc.owner_id:
            raise ValidationError("Document owner already has full access.")
        if self._profiles.get_by_id(target_user_id) is None:
            raise NotFoundError("Target user profile was not found.")

        existing = self._permissions.get_for_user_and_document(doc.id, target_user_id)
        if existing is not None:
            raise ConflictError("Permission already exists for this user on the document.")

        grant = self._permissions.create(
            document_id=doc.id,
            user_id=target_user_id,
            granted_by=actor.id,
            permission_level=permission_level,
        )
        self._audit.record(
            actor_id=actor.id,
            action="document.permission_granted",
            resource_type="document_permission",
            resource_id=grant.id,
            metadata={
                "document_id": str(doc.id),
                "target_user_id": str(target_user_id),
                "permission_level": permission_level.value,
            },
        )
        return grant

    def update_permission(
        self,
        *,
        document_id: UUID,
        target_user_id: UUID,
        permission_level: PermissionLevel,
        actor: UserProfile,
    ) -> DocumentPermissionRecord:
        """Update an existing sharing level (owner or admin only)."""
        doc = self._get_document_or_404(document_id)
        self._require_owner_or_admin(doc, actor, "update_permission")

        existing = self._permissions.get_for_user_and_document(doc.id, target_user_id)
        if existing is None:
            raise NotFoundError("Document permission was not found.")

        updated = self._permissions.update_level(
            document_id=doc.id,
            user_id=target_user_id,
            permission_level=permission_level,
        )
        self._audit.record(
            actor_id=actor.id,
            action="document.permission_updated",
            resource_type="document_permission",
            resource_id=updated.id,
            metadata={
                "document_id": str(doc.id),
                "target_user_id": str(target_user_id),
                "previous_level": existing.permission_level.value,
                "permission_level": permission_level.value,
            },
        )
        return updated

    def revoke_permission(
        self,
        *,
        document_id: UUID,
        target_user_id: UUID,
        actor: UserProfile,
    ) -> None:
        """Revoke explicit sharing access (owner or admin only)."""
        doc = self._get_document_or_404(document_id)
        self._require_owner_or_admin(doc, actor, "revoke_permission")

        existing = self._permissions.get_for_user_and_document(doc.id, target_user_id)
        if existing is None:
            raise NotFoundError("Document permission was not found.")

        self._permissions.delete_for_user_and_document(doc.id, target_user_id)
        self._audit.record(
            actor_id=actor.id,
            action="document.permission_revoked",
            resource_type="document_permission",
            resource_id=existing.id,
            metadata={
                "document_id": str(doc.id),
                "target_user_id": str(target_user_id),
                "revoked_level": existing.permission_level.value,
            },
        )

    def get_processing_status(
        self, document_id: UUID, actor: UserProfile
    ) -> tuple[DocumentRecord, IngestionJobRecord | None]:
        """Return document processing status and latest ingestion job (owner or admin only)."""
        doc = self._get_document_or_404(document_id)
        self._require_owner_or_admin(doc, actor, "ingestion_status")
        latest_job = self._jobs.get_latest_for_document(doc.id)
        return doc, latest_job

    def retry_failed_ingestion(
        self, document_id: UUID, actor: UserProfile
    ) -> tuple[DocumentRecord, IngestionJobRecord]:
        """Retry ingestion for a failed document when no active job exists (owner or admin)."""
        doc = self._get_document_or_404(document_id)
        self._require_owner_or_admin(doc, actor, "retry_ingestion")

        if doc.status == DocumentStatus.ARCHIVED:
            raise InvalidStateTransitionError("Archived documents cannot be retried directly.")
        if doc.status != DocumentStatus.FAILED:
            raise InvalidStateTransitionError(
                f"Only failed documents can be retried (current status: '{doc.status.value}')."
            )

        active_job = self._jobs.get_active_for_document(doc.id)
        if active_job is not None:
            raise ConflictError("An active ingestion job is already queued or processing.")

        if hasattr(self._jobs, "retry_failed_document"):
            job = self._jobs.retry_failed_document(doc.id)  # type: ignore[attr-defined]
            updated_doc = self._documents.get_by_id(doc.id) or doc
        else:
            updated_doc = self._documents.update_status(doc.id, DocumentStatus.PENDING)
            try:
                job = self._jobs.create_queued(doc.id)
            except Exception:
                try:
                    self._documents.update_status(doc.id, DocumentStatus.FAILED)
                except Exception:
                    logger.exception("Failed compensating status rollback during retry failure.")
                raise

        self._audit.record(
            actor_id=actor.id,
            action="document.ingestion_retried",
            resource_type="document",
            resource_id=doc.id,
            metadata={"ingestion_job_id": str(job.id)},
        )
        return updated_doc, job

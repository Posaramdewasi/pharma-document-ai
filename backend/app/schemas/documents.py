"""Document, sharing permission, and ingestion job API schemas."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.models.domain import DocumentStatus, IngestionJobStatus, PermissionLevel


class DocumentResponse(BaseModel):
    """Document metadata returned by API endpoints."""

    id: UUID
    owner_id: UUID
    title: str
    original_filename: str
    mime_type: str
    file_size: int
    status: DocumentStatus
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """List of documents accessible to the current caller."""

    items: list[DocumentResponse]
    total: int


class DocumentUpdateRequest(BaseModel):
    """Request to update editable document metadata (title only)."""

    title: str = Field(min_length=1, max_length=255)

    @field_validator("title")
    @classmethod
    def strip_non_empty_title(cls, value: str) -> str:
        """Ensure title is non-blank after trimming."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Title must not be blank.")
        return cleaned


class DocumentDownloadResponse(BaseModel):
    """Short-lived signed download URL response for private storage."""

    document_id: UUID
    signed_url: str
    expires_in: int


class DocumentArchiveResponse(BaseModel):
    """Confirmation payload after archiving a document."""

    document: DocumentResponse
    message: str


class PermissionCreateRequest(BaseModel):
    """Request to grant document access to another user."""

    user_id: UUID
    permission_level: PermissionLevel = PermissionLevel.READ


class PermissionUpdateRequest(BaseModel):
    """Request to modify an existing user's permission level."""

    permission_level: PermissionLevel


class PermissionResponse(BaseModel):
    """Document permission grant record."""

    id: UUID
    document_id: UUID
    user_id: UUID
    granted_by: UUID
    permission_level: PermissionLevel
    created_at: datetime


class PermissionListResponse(BaseModel):
    """List of permission grants on a document."""

    document_id: UUID
    items: list[PermissionResponse]
    total: int


class IngestionJobResponse(BaseModel):
    """Processing status for a document's latest ingestion job."""

    id: UUID
    document_id: UUID
    status: IngestionJobStatus
    attempts: int
    error_message: str | None = None
    next_retry_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class DocumentProcessingStatusResponse(BaseModel):
    """Combined document status and latest ingestion job state."""

    document_id: UUID
    document_status: DocumentStatus
    latest_job: IngestionJobResponse | None = None


class RetryIngestionResponse(BaseModel):
    """Response when a failed ingestion job is queued for retry."""

    document_id: UUID
    document_status: DocumentStatus
    job: IngestionJobResponse

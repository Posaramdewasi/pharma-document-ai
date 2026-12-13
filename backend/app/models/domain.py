"""Typed domain models matching the PostgreSQL schema in 001/002 migrations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID


class UserRole(str, Enum):
    """Authoritative user roles stored in public.profiles.role."""

    ADMIN = "admin"
    EMPLOYEE = "employee"


class DocumentStatus(str, Enum):
    """Document lifecycle states enforced by public.documents.status."""

    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    ARCHIVED = "archived"


class PermissionLevel(str, Enum):
    """Explicit document sharing levels in public.document_permissions."""

    READ = "read"
    WRITE = "write"
    ADMIN = "admin"


class IngestionJobStatus(str, Enum):
    """Asynchronous job states in public.ingestion_jobs."""

    QUEUED = "queued"
    PROCESSING = "processing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


# Matches public.enforce_document_status_transition() in 001_initial_schema.sql.
ALLOWED_DOCUMENT_STATUS_TRANSITIONS: dict[DocumentStatus, frozenset[DocumentStatus]] = {
    DocumentStatus.PENDING: frozenset(
        {DocumentStatus.PROCESSING, DocumentStatus.FAILED, DocumentStatus.ARCHIVED}
    ),
    DocumentStatus.PROCESSING: frozenset(
        {
            DocumentStatus.READY,
            DocumentStatus.FAILED,
            DocumentStatus.PENDING,
            DocumentStatus.ARCHIVED,
        }
    ),
    DocumentStatus.READY: frozenset({DocumentStatus.PENDING, DocumentStatus.ARCHIVED}),
    DocumentStatus.FAILED: frozenset(
        {DocumentStatus.PENDING, DocumentStatus.PROCESSING, DocumentStatus.ARCHIVED}
    ),
    DocumentStatus.ARCHIVED: frozenset({DocumentStatus.PENDING}),
}


@dataclass(frozen=True, slots=True)
class AuthenticatedClaims:
    """Verified subject claims extracted from a Supabase JWT."""

    user_id: UUID
    email: str | None = None
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class UserProfile:
    """Authoritative user profile record from public.profiles."""

    id: UUID
    role: UserRole
    full_name: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """Row representation for public.documents."""

    id: UUID
    owner_id: UUID
    title: str
    original_filename: str
    storage_path: str
    mime_type: str
    file_size: int
    status: DocumentStatus
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class DocumentPermissionRecord:
    """Row representation for public.document_permissions."""

    id: UUID
    document_id: UUID
    user_id: UUID
    granted_by: UUID
    permission_level: PermissionLevel
    created_at: datetime


@dataclass(frozen=True, slots=True)
class PreparedChunk:
    """Extracted, normalized chunk prepared for persistence (with optional embedding)."""

    chunk_index: int
    chunk_text: str
    page_number: int | None = None
    section: str | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None
    embedding: tuple[float, ...] | None = None
    embedding_model: str | None = None


@dataclass(frozen=True, slots=True)
class DocumentChunkRecord:
    """Row representation for public.document_chunks."""

    id: UUID
    document_id: UUID
    chunk_index: int
    chunk_text: str
    page_number: int | None = None
    section: str | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None
    embedding_model: str | None = None
    created_at: datetime | None = None
    embedding: tuple[float, ...] | None = None


class MessageRole(str, Enum):
    """Allowed speaker roles in public.messages."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass(frozen=True, slots=True)
class ConversationRecord:
    """Row representation for public.conversations."""

    id: UUID
    user_id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class MessageRecord:
    """Row representation for public.messages."""

    id: UUID
    conversation_id: UUID
    role: MessageRole
    content: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Authorized semantic search hit returned by vector similarity retrieval."""

    chunk_id: UUID
    document_id: UUID
    document_title: str
    original_filename: str
    mime_type: str
    chunk_index: int
    chunk_text: str
    similarity: float
    page_number: int | None = None
    section: str | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None
    embedding_model: str | None = None


@dataclass(frozen=True, slots=True)
class CitationReference:
    """Verified source citation grounded in an actual retrieved chunk."""

    citation_number: int
    chunk_id: UUID
    document_id: UUID
    document_title: str
    original_filename: str
    mime_type: str
    chunk_index: int
    similarity: float
    excerpt: str
    chunk_text: str = ""
    page_number: int | None = None
    section: str | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None


@dataclass(frozen=True, slots=True)
class IngestionJobRecord:
    """Row representation for public.ingestion_jobs."""

    id: UUID
    document_id: UUID
    status: IngestionJobStatus
    attempts: int
    error_message: str | None
    next_retry_at: datetime | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class AuditLogEntry:
    """Immutable audit record written to public.audit_logs."""

    actor_id: UUID | None
    action: str
    resource_type: str
    resource_id: UUID | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

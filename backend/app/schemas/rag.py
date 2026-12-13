"""Pydantic request and response schemas for semantic search and RAG Q&A."""

from __future__ import annotations

from datetime import datetime
import math
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.models.domain import MessageRole


class RagSearchRequest(BaseModel):
    """Semantic similarity search request over authorized ready documents."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    document_ids: list[UUID] | None = Field(default=None, min_length=1, max_length=25)

    @field_validator("query")
    @classmethod
    def strip_non_empty_query(cls, value: str) -> str:
        """Reject whitespace-only search queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query must not be blank.")
        return cleaned

    @field_validator("min_similarity")
    @classmethod
    def validate_finite_similarity(cls, value: float | None) -> float | None:
        """Ensure similarity threshold is finite."""
        if value is not None and not math.isfinite(value):
            raise ValueError("min_similarity must be finite.")
        return value


class RagSearchChunkResponse(BaseModel):
    """Authorized retrieved chunk hit with source metadata."""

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


class RagSearchResponse(BaseModel):
    """Semantic similarity search response."""

    query: str
    items: list[RagSearchChunkResponse]
    total: int


class RagChatRequest(BaseModel):
    """Authenticated RAG Q&A chat turn request."""

    question: str = Field(min_length=1, max_length=2000)
    conversation_id: UUID | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    document_ids: list[UUID] | None = Field(default=None, min_length=1, max_length=25)

    @field_validator("question")
    @classmethod
    def strip_non_empty_question(cls, value: str) -> str:
        """Reject whitespace-only questions."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned

    @field_validator("min_similarity")
    @classmethod
    def validate_finite_chat_similarity(cls, value: float | None) -> float | None:
        """Ensure similarity threshold is finite."""
        if value is not None and not math.isfinite(value):
            raise ValueError("min_similarity must be finite.")
        return value


class CitationResponse(BaseModel):
    """Verified source citation mapped directly to a retrieved chunk."""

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


class RagChatResponse(BaseModel):
    """Grounded RAG chat answer with verified citations and persisted turn IDs."""

    conversation_id: UUID
    user_message_id: UUID
    assistant_message_id: UUID
    answer: str
    citations: list[CitationResponse]
    insufficient_evidence: bool
    provider: str | None = None
    model: str | None = None


class ConversationSummaryResponse(BaseModel):
    """Summary metadata for a user's Q&A conversation."""

    id: UUID
    user_id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """List of conversations owned by the authenticated caller."""

    items: list[ConversationSummaryResponse]
    total: int


class MessageResponse(BaseModel):
    """Persisted conversation message."""

    id: UUID
    conversation_id: UUID
    role: MessageRole
    content: str
    created_at: datetime


class ConversationDetailResponse(BaseModel):
    """Conversation metadata and chronological message history."""

    conversation: ConversationSummaryResponse
    messages: list[MessageResponse]

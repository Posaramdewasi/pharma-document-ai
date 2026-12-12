"""Repositories for user Q&A conversations and messages."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import UUID

from supabase import Client

from app.core.exceptions import ConflictError, NotFoundError
from app.models.domain import ConversationRecord, MessageRecord, MessageRole
from app.repositories.base import parse_datetime, parse_uuid


class ConversationRepositoryProtocol(Protocol):
    """Contract for per-user conversation persistence."""

    def create(self, *, user_id: UUID, title: str) -> ConversationRecord:
        """Create a new conversation owned by user_id."""

    def get_by_id(self, conversation_id: UUID) -> ConversationRecord | None:
        """Return conversation by ID, or None if absent."""

    def list_for_user(self, user_id: UUID) -> list[ConversationRecord]:
        """List conversations owned by user_id ordered most recently updated first."""

    def touch(self, conversation_id: UUID) -> None:
        """Bump updated_at timestamp on an existing conversation."""

    def delete_by_id(self, conversation_id: UUID) -> None:
        """Delete conversation by ID."""


class MessageRepositoryProtocol(Protocol):
    """Contract for conversation message persistence."""

    def create(
        self, *, conversation_id: UUID, role: MessageRole, content: str
    ) -> MessageRecord:
        """Persist a new message row inside a conversation."""

    def list_for_conversation(
        self, conversation_id: UUID, *, limit: int | None = None
    ) -> list[MessageRecord]:
        """List messages for a conversation in chronological order."""


def _row_to_conversation(row: dict[str, Any]) -> ConversationRecord:
    return ConversationRecord(
        id=parse_uuid(row["id"]),
        user_id=parse_uuid(row["user_id"]),
        title=row["title"],
        created_at=parse_datetime(row["created_at"]),
        updated_at=parse_datetime(row["updated_at"]),
    )


def _row_to_message(row: dict[str, Any]) -> MessageRecord:
    return MessageRecord(
        id=parse_uuid(row["id"]),
        conversation_id=parse_uuid(row["conversation_id"]),
        role=MessageRole(row["role"]),
        content=row["content"],
        created_at=parse_datetime(row["created_at"]),
    )


class SupabaseConversationRepository:
    """Supabase PostgREST repository for public.conversations (service-role)."""

    def __init__(self, client: Client) -> None:
        self._client = client

    def create(self, *, user_id: UUID, title: str) -> ConversationRecord:
        resp = (
            self._client.table("conversations")
            .insert({"user_id": str(user_id), "title": title})
            .execute()
        )
        rows = resp.data or []
        if not rows:
            raise ConflictError("Conversation insert returned no data.")
        return _row_to_conversation(rows[0])

    def get_by_id(self, conversation_id: UUID) -> ConversationRecord | None:
        resp = (
            self._client.table("conversations")
            .select("*")
            .eq("id", str(conversation_id))
            .limit(1)
            .execute()
        )
        rows = resp.data or []
        return _row_to_conversation(rows[0]) if rows else None

    def list_for_user(self, user_id: UUID) -> list[ConversationRecord]:
        resp = (
            self._client.table("conversations")
            .select("*")
            .eq("user_id", str(user_id))
            .order("updated_at", desc=True)
            .execute()
        )
        return [_row_to_conversation(row) for row in (resp.data or [])]

    def touch(self, conversation_id: UUID) -> None:
        self._client.table("conversations").update(
            {"updated_at": datetime.now(timezone.utc).isoformat()}
        ).eq("id", str(conversation_id)).execute()

    def delete_by_id(self, conversation_id: UUID) -> None:
        resp = (
            self._client.table("conversations")
            .delete()
            .eq("id", str(conversation_id))
            .execute()
        )
        if not (resp.data or []):
            raise NotFoundError("Conversation was not found.")


class SupabaseMessageRepository:
    """Supabase PostgREST repository for public.messages (service-role)."""

    def __init__(self, client: Client) -> None:
        self._client = client

    def create(
        self, *, conversation_id: UUID, role: MessageRole, content: str
    ) -> MessageRecord:
        resp = (
            self._client.table("messages")
            .insert(
                {
                    "conversation_id": str(conversation_id),
                    "role": role.value,
                    "content": content,
                }
            )
            .execute()
        )
        rows = resp.data or []
        if not rows:
            raise ConflictError("Message insert returned no data.")
        return _row_to_message(rows[0])

    def list_for_conversation(
        self, conversation_id: UUID, *, limit: int | None = None
    ) -> list[MessageRecord]:
        resp = (
            self._client.table("messages")
            .select("*")
            .eq("conversation_id", str(conversation_id))
            .order("created_at", desc=False)
            .execute()
        )
        records = [_row_to_message(row) for row in (resp.data or [])]
        if limit is not None and limit >= 0:
            return records[-limit:] if limit > 0 else []
        return records

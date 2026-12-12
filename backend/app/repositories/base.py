"""Shared row parsing helpers for repository implementations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID


def parse_uuid(value: Any) -> UUID:
    """Parse a UUID value from a database row."""
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


def parse_optional_uuid(value: Any) -> UUID | None:
    """Parse a nullable UUID value from a database row."""
    if value is None:
        return None
    return parse_uuid(value)


def parse_datetime(value: Any) -> datetime:
    """Parse an ISO-8601 timestamp from PostgREST into a timezone-aware datetime."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def parse_optional_datetime(value: Any) -> datetime | None:
    """Parse a nullable timestamp from a database row."""
    if value is None:
        return None
    return parse_datetime(value)

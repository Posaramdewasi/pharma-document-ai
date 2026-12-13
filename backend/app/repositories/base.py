"""Shared row parsing and transient transport retry helpers for repositories."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import logging
import time
from typing import Any, TypeVar
from uuid import UUID

import httpx

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Safe for reads, atomic RPCs (replace_document_chunks), and idempotent keyed PATCHes.
IDEMPOTENT_TRANSPORT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    httpx.TransportError,
    httpx.TimeoutException,
)

# Restrict non-idempotent inserts/appends to pre-response connect/write drops so a
# lost response after commit cannot duplicate rows on retry.
PRE_RESPONSE_TRANSPORT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.WriteError,
)


def execute_with_transport_retry(
    operation: Callable[[], _T],
    *,
    operation_name: str,
    max_retries: int = 2,
    base_delay_seconds: float = 0.5,
    retry_exceptions: tuple[type[BaseException], ...] = IDEMPOTENT_TRANSPORT_EXCEPTIONS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> _T:
    """Execute a Supabase client call with bounded retries on transient transport failures."""
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative.")

    for attempt in range(max_retries + 1):
        try:
            return operation()
        except retry_exceptions as exc:
            if attempt >= max_retries:
                raise
            delay = min(base_delay_seconds * (2**attempt), 5.0)
            logger.warning(
                "Supabase %s transient %s (attempt %s/%s); retrying.",
                operation_name,
                type(exc).__name__,
                attempt + 1,
                max_retries + 1,
            )
            sleep_fn(delay)

    raise AssertionError("Unreachable transport retry exit.")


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

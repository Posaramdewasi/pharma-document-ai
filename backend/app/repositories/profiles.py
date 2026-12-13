"""Profile repository for public.profiles."""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any, Protocol
from uuid import UUID

from supabase import Client

from app.core.exceptions import NotFoundError
from app.models.domain import UserProfile, UserRole
from app.repositories.base import (
    IDEMPOTENT_TRANSPORT_EXCEPTIONS,
    execute_with_transport_retry,
    parse_optional_datetime,
    parse_uuid,
)


class ProfileRepositoryProtocol(Protocol):
    """Contract for profile persistence operations."""

    def get_by_id(self, user_id: UUID) -> UserProfile | None:
        """Return a user profile by ID, or None if not found."""

    def list_all(self) -> list[UserProfile]:
        """Return all user profiles ordered by creation date."""

    def update_role(self, user_id: UUID, role: UserRole) -> UserProfile:
        """Update a user's authoritative role and return the updated profile."""

    def count_admins(self) -> int:
        """Count profiles holding the admin role."""


def _row_to_profile(row: dict[str, Any]) -> UserProfile:
    return UserProfile(
        id=parse_uuid(row["id"]),
        full_name=row.get("full_name"),
        role=UserRole(row["role"]),
        created_at=parse_optional_datetime(row.get("created_at")),
        updated_at=parse_optional_datetime(row.get("updated_at")),
    )


class SupabaseProfileRepository:
    """Supabase PostgREST repository for public.profiles (service-role)."""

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

    def get_by_id(self, user_id: UUID) -> UserProfile | None:
        """Fetch a single profile by user ID."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("profiles")
                .select("id, full_name, role, created_at, updated_at")
                .eq("id", str(user_id))
                .limit(1)
                .execute()
            ),
            operation_name="profiles.get_by_id",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        rows = resp.data or []
        if not rows:
            return None
        return _row_to_profile(rows[0])

    def list_all(self) -> list[UserProfile]:
        """List all user profiles (intended for admin endpoints only)."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("profiles")
                .select("id, full_name, role, created_at, updated_at")
                .order("created_at", desc=False)
                .execute()
            ),
            operation_name="profiles.list_all",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        return [_row_to_profile(row) for row in (resp.data or [])]

    def update_role(self, user_id: UUID, role: UserRole) -> UserProfile:
        """Update a profile's role and return the updated row."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("profiles")
                .update({"role": role.value})
                .eq("id", str(user_id))
                .execute()
            ),
            operation_name="profiles.update_role",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        rows = resp.data or []
        if not rows:
            raise NotFoundError("Target user profile was not found.")
        return _row_to_profile(rows[0])

    def count_admins(self) -> int:
        """Return total number of admin profiles."""
        resp = execute_with_transport_retry(
            lambda: (
                self._client.table("profiles")
                .select("id", count="exact")
                .eq("role", UserRole.ADMIN.value)
                .execute()
            ),
            operation_name="profiles.count_admins",
            max_retries=self._max_transport_retries,
            retry_exceptions=IDEMPOTENT_TRANSPORT_EXCEPTIONS,
            sleep_fn=self._sleep_fn,
        )
        if resp.count is not None:
            return int(resp.count)
        return len(resp.data or [])

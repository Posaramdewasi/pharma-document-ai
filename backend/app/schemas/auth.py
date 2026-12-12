"""Authentication and profile management schemas."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from app.models.domain import UserRole


class UserProfileResponse(BaseModel):
    """Public-safe representation of a user profile."""

    id: UUID
    full_name: str | None = None
    role: UserRole
    created_at: datetime | None = None
    updated_at: datetime | None = None


class AdminRoleUpdateRequest(BaseModel):
    """Admin-only payload for changing a user's authoritative role."""

    role: UserRole


class AdminProfileListResponse(BaseModel):
    """Admin-only list of user profiles."""

    items: list[UserProfileResponse]
    total: int

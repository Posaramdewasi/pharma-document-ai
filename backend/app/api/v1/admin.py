"""Admin-only user profile listing and role management endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends

from app.api.dependencies import get_admin_service, require_admin
from app.models.domain import UserProfile
from app.schemas.auth import (
    AdminProfileListResponse,
    AdminRoleUpdateRequest,
    UserProfileResponse,
)
from app.services.admin import AdminService

router = APIRouter(prefix="/admin", tags=["admin"])


def _to_profile_response(profile: UserProfile) -> UserProfileResponse:
    return UserProfileResponse(
        id=profile.id,
        full_name=profile.full_name,
        role=profile.role,
        created_at=profile.created_at,
        updated_at=profile.updated_at,
    )


@router.get("/users", response_model=AdminProfileListResponse, summary="List all user profiles")
def list_users(
    current_admin: UserProfile = Depends(require_admin),
    admin_service: AdminService = Depends(get_admin_service),
) -> AdminProfileListResponse:
    """List all user profiles (admin only)."""
    profiles = admin_service.list_profiles(current_admin)
    items = [_to_profile_response(p) for p in profiles]
    return AdminProfileListResponse(items=items, total=len(items))


@router.patch(
    "/users/{user_id}/role",
    response_model=UserProfileResponse,
    summary="Update a user's authoritative role",
)
def update_user_role(
    user_id: UUID,
    payload: AdminRoleUpdateRequest,
    current_admin: UserProfile = Depends(require_admin),
    admin_service: AdminService = Depends(get_admin_service),
) -> UserProfileResponse:
    """Change a user's role in public.profiles (admin only)."""
    updated = admin_service.update_user_role(
        target_user_id=user_id,
        new_role=payload.role,
        actor=current_admin,
    )
    return _to_profile_response(updated)

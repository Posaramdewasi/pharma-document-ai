"""Authentication and current-user profile endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.dependencies import get_current_user
from app.models.domain import UserProfile
from app.schemas.auth import UserProfileResponse

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/me", response_model=UserProfileResponse, summary="Get current user profile")
def get_me(current_user: UserProfile = Depends(get_current_user)) -> UserProfileResponse:
    """Return the authenticated caller's authoritative profile from the database."""
    return UserProfileResponse(
        id=current_user.id,
        full_name=current_user.full_name,
        role=current_user.role,
        created_at=current_user.created_at,
        updated_at=current_user.updated_at,
    )

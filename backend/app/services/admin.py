"""Admin-only profile listing and role management service."""

from __future__ import annotations

from uuid import UUID

from app.core.exceptions import AuthorizationError, ConflictError, NotFoundError
from app.models.domain import UserProfile, UserRole
from app.repositories.profiles import ProfileRepositoryProtocol
from app.services.audit import AuditService


class AdminService:
    """Enforces admin-only profile visibility and role mutations with audit logging."""

    def __init__(
        self,
        *,
        profiles_repo: ProfileRepositoryProtocol,
        audit: AuditService,
    ) -> None:
        self._profiles = profiles_repo
        self._audit = audit

    def _require_admin(self, actor: UserProfile, action_attempted: str) -> None:
        if actor.role != UserRole.ADMIN:
            self._audit.record(
                actor_id=actor.id,
                action="auth.forbidden",
                resource_type="profile",
                metadata={"reason": f"{action_attempted}_requires_admin"},
            )
            raise AuthorizationError("Administrator privileges are required.")

    def list_profiles(self, actor: UserProfile) -> list[UserProfile]:
        """List all user profiles (admin only) and record audit event."""
        self._require_admin(actor, "list_profiles")
        profiles = self._profiles.list_all()
        self._audit.record(
            actor_id=actor.id,
            action="admin.users_listed",
            resource_type="profile",
            metadata={"count": len(profiles)},
        )
        return profiles

    def update_user_role(
        self,
        *,
        target_user_id: UUID,
        new_role: UserRole,
        actor: UserProfile,
    ) -> UserProfile:
        """Update a user's role in public.profiles while preventing last-admin removal."""
        self._require_admin(actor, "update_role")

        target = self._profiles.get_by_id(target_user_id)
        if target is None:
            raise NotFoundError("Target user profile was not found.")

        if target.role == UserRole.ADMIN and new_role != UserRole.ADMIN:
            if self._profiles.count_admins() <= 1:
                raise ConflictError("Cannot demote the last remaining administrator.")

        if target.role == new_role:
            return target

        updated = self._profiles.update_role(target_user_id, new_role)
        self._audit.record(
            actor_id=actor.id,
            action="profile.role_updated",
            resource_type="profile",
            resource_id=target_user_id,
            metadata={
                "old_role": target.role.value,
                "new_role": new_role.value,
            },
        )
        return updated

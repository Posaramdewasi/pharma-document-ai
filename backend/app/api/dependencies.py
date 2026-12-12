"""FastAPI dependency injection for auth, profiles, storage, and services."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import logging

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from supabase import Client

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError, AuthorizationError
from app.core.security import SupabaseJWTVerifier
from app.core.supabase import StorageBackend, SupabaseStorageService, build_service_role_client
from app.models.domain import AuthenticatedClaims, UserProfile, UserRole
from app.repositories.audit_logs import SupabaseAuditLogRepository
from app.repositories.chunks import SupabaseDocumentChunkRepository
from app.repositories.conversations import (
    SupabaseConversationRepository,
    SupabaseMessageRepository,
)
from app.repositories.documents import SupabaseDocumentRepository
from app.repositories.ingestion_jobs import SupabaseIngestionJobRepository
from app.repositories.permissions import SupabaseDocumentPermissionRepository
from app.repositories.profiles import ProfileRepositoryProtocol, SupabaseProfileRepository
from app.services.admin import AdminService
from app.services.audit import AuditService
from app.services.documents import DocumentService
from app.services.embeddings import EmbeddingServiceProtocol, VoyageEmbeddingService
from app.services.llm import LLMProviderProtocol, build_llm_provider
from app.services.rag import RagService

logger = logging.getLogger(__name__)
_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings() -> Settings:
    """Provide cached application settings."""
    return get_settings()


@lru_cache
def _cached_service_client(url: str, key: str) -> Client:
    from supabase import create_client

    return create_client(url, key)


@lru_cache(maxsize=8)
def _cached_jwt_verifier(
    supabase_url: str | None,
    audience: str,
    secret_digest: str | None,
    app_env: str,
    jwks_timeout: float,
    jwks_cache_ttl: int,
    raw_secret: str | None,
) -> SupabaseJWTVerifier:
    # secret_digest participates in cache lookup while raw_secret builds Settings cleanly.
    _ = secret_digest
    cfg = Settings(
        _env_file=None,
        APP_ENV=app_env,  # type: ignore[arg-type]
        SUPABASE_URL=supabase_url,
        SUPABASE_JWT_AUDIENCE=audience,
        SUPABASE_JWT_SECRET=raw_secret,
        JWKS_TIMEOUT_SECONDS=jwks_timeout,
        JWKS_CACHE_TTL_SECONDS=jwks_cache_ttl,
    )
    return SupabaseJWTVerifier(cfg)


def get_service_client(
    settings: Settings = Depends(get_app_settings),
) -> Client:
    """Provide backend service-role Supabase client (fails closed if unconfigured)."""
    if not settings.SUPABASE_URL or settings.SUPABASE_SERVICE_ROLE_KEY is None:
        # Delegate to build_service_role_client to raise ServiceConfigurationError.
        return build_service_role_client(settings)
    return _cached_service_client(
        settings.SUPABASE_URL,
        settings.SUPABASE_SERVICE_ROLE_KEY.get_secret_value(),
    )


def get_jwt_verifier(
    settings: Settings = Depends(get_app_settings),
) -> SupabaseJWTVerifier:
    """Provide a cached SupabaseJWTVerifier so JWKS keys stay cached across requests."""
    raw_secret = (
        settings.SUPABASE_JWT_SECRET.get_secret_value()
        if settings.SUPABASE_JWT_SECRET is not None
        else None
    )
    secret_digest = (
        hashlib.sha256(raw_secret.encode("utf-8")).hexdigest()
        if raw_secret is not None
        else None
    )
    return _cached_jwt_verifier(
        settings.SUPABASE_URL,
        settings.SUPABASE_JWT_AUDIENCE,
        secret_digest,
        settings.APP_ENV,
        settings.JWKS_TIMEOUT_SECONDS,
        settings.JWKS_CACHE_TTL_SECONDS,
        raw_secret,
    )


def get_profile_repository(
    client: Client = Depends(get_service_client),
) -> ProfileRepositoryProtocol:
    """Provide profile repository backed by service-role client."""
    return SupabaseProfileRepository(client)


def get_audit_service(
    client: Client = Depends(get_service_client),
) -> AuditService:
    """Provide sanitized audit logging service."""
    return AuditService(SupabaseAuditLogRepository(client))


def get_storage_backend(
    settings: Settings = Depends(get_app_settings),
    client: Client = Depends(get_service_client),
) -> StorageBackend:
    """Provide private Supabase Storage wrapper."""
    return SupabaseStorageService(client, settings.SUPABASE_STORAGE_BUCKET)


def get_document_service(
    settings: Settings = Depends(get_app_settings),
    client: Client = Depends(get_service_client),
    storage: StorageBackend = Depends(get_storage_backend),
    audit: AuditService = Depends(get_audit_service),
) -> DocumentService:
    """Provide DocumentService with injected repositories and private storage."""
    return DocumentService(
        settings=settings,
        documents_repo=SupabaseDocumentRepository(client),
        permissions_repo=SupabaseDocumentPermissionRepository(client),
        jobs_repo=SupabaseIngestionJobRepository(client),
        profiles_repo=SupabaseProfileRepository(client),
        storage=storage,
        audit=audit,
    )


def get_admin_service(
    profiles_repo: ProfileRepositoryProtocol = Depends(get_profile_repository),
    audit: AuditService = Depends(get_audit_service),
) -> AdminService:
    """Provide AdminService with injected profile repository and audit service."""
    return AdminService(profiles_repo=profiles_repo, audit=audit)


def get_embedding_service(
    settings: Settings = Depends(get_app_settings),
) -> EmbeddingServiceProtocol:
    """Provide hosted Voyage AI embedding service."""
    return VoyageEmbeddingService(settings)


def get_llm_provider(
    settings: Settings = Depends(get_app_settings),
) -> LLMProviderProtocol:
    """Provide configured hosted LLM provider abstraction."""
    return build_llm_provider(settings)


def get_rag_service(
    settings: Settings = Depends(get_app_settings),
    client: Client = Depends(get_service_client),
    embedding_service: EmbeddingServiceProtocol = Depends(get_embedding_service),
    llm_provider: LLMProviderProtocol = Depends(get_llm_provider),
    audit: AuditService = Depends(get_audit_service),
) -> RagService:
    """Provide permission-filtered RagService with injected repositories and AI providers."""
    return RagService(
        settings=settings,
        documents_repo=SupabaseDocumentRepository(client),
        permissions_repo=SupabaseDocumentPermissionRepository(client),
        chunks_repo=SupabaseDocumentChunkRepository(client),
        conversations_repo=SupabaseConversationRepository(client),
        messages_repo=SupabaseMessageRepository(client),
        embedding_service=embedding_service,
        llm_provider=llm_provider,
        audit=audit,
    )


def get_current_claims(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    verifier: SupabaseJWTVerifier = Depends(get_jwt_verifier),
) -> AuthenticatedClaims:
    """Extract and verify Bearer JWT without logging tokens."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Bearer authentication token is required.")
    return verifier.verify(credentials.credentials)


def get_current_user(
    claims: AuthenticatedClaims = Depends(get_current_claims),
    profiles_repo: ProfileRepositoryProtocol = Depends(get_profile_repository),
) -> UserProfile:
    """Load the authoritative user profile and role from public.profiles."""
    profile = profiles_repo.get_by_id(claims.user_id)
    if profile is None:
        raise AuthenticationError("User profile is not provisioned.")
    return profile


def require_admin(
    current_user: UserProfile = Depends(get_current_user),
    audit: AuditService = Depends(get_audit_service),
) -> UserProfile:
    """Ensure the authenticated user holds the authoritative admin role.

    Records an `auth.forbidden` audit event on failure without masking the 403
    response if audit persistence experiences a transient error.
    """
    if current_user.role != UserRole.ADMIN:
        try:
            audit.record(
                actor_id=current_user.id,
                action="auth.forbidden",
                resource_type="admin",
                metadata={"reason": "admin_role_required"},
            )
        except Exception as exc:
            logger.warning(
                "Failed to record auth.forbidden audit event (%s).",
                type(exc).__name__,
            )
        raise AuthorizationError("Administrator privileges are required.")
    return current_user

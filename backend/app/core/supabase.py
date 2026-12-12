"""Supabase service-role client factory and private storage wrapper.

All database and storage operations in Phase 2 run with the backend-only
`SUPABASE_SERVICE_ROLE_KEY`, after explicit FastAPI authentication and
authorization checks. Public bucket URLs are never exposed.
"""

from __future__ import annotations

from typing import Protocol
from urllib.parse import urlparse

from supabase import Client, create_client
from storage3.exceptions import StorageApiError

from app.core.config import Settings
from app.core.exceptions import AppError, ServiceConfigurationError


class StorageBackend(Protocol):
    """Protocol for private object storage operations."""

    def upload(self, path: str, data: bytes, content_type: str) -> None:
        """Upload object bytes to the private storage bucket."""

    def download(self, path: str) -> bytes:
        """Download object bytes from the private storage bucket."""

    def delete(self, path: str) -> None:
        """Delete an object from the private storage bucket."""

    def create_signed_url(self, path: str, expires_in: int) -> str:
        """Create a short-lived signed download URL for an object."""


def build_service_role_client(settings: Settings) -> Client:
    """Create a Supabase client authenticated with the backend service-role key."""
    if not settings.SUPABASE_URL or settings.SUPABASE_SERVICE_ROLE_KEY is None:
        raise ServiceConfigurationError(
            "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be configured."
        )
    return create_client(
        settings.SUPABASE_URL,
        settings.SUPABASE_SERVICE_ROLE_KEY.get_secret_value(),
    )


class SupabaseStorageService:
    """Private Supabase Storage bucket operations via service-role client."""

    def __init__(self, client: Client, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    def upload(self, path: str, data: bytes, content_type: str) -> None:
        """Upload document bytes into the private bucket without overwrite."""
        try:
            self._client.storage.from_(self._bucket).upload(
                path=path,
                file=data,
                file_options={"content-type": content_type, "upsert": "false"},
            )
        except Exception as exc:
            raise AppError("Failed to store uploaded document.", status_code=502) from exc

    def download(self, path: str) -> bytes:
        """Download document bytes from the private bucket."""
        try:
            payload = self._client.storage.from_(self._bucket).download(path)
        except Exception as exc:
            raise AppError("Failed to download document from storage.", status_code=502) from exc
        if not isinstance(payload, (bytes, bytearray)):
            raise AppError("Storage returned unexpected payload type.", status_code=502)
        return bytes(payload)

    def delete(self, path: str) -> None:
        """Delete document object from the private bucket idempotently."""
        try:
            self._client.storage.from_(self._bucket).remove([path])
        except StorageApiError as exc:
            status_str = str(getattr(exc, "status", ""))
            code = str(getattr(exc, "code", "")).lower()
            if status_str == "404" or code in {"not_found", "no_such_key"}:
                return
            raise AppError("Failed to remove document from storage.", status_code=502) from exc
        except Exception as exc:
            raise AppError("Failed to remove document from storage.", status_code=502) from exc

    def create_signed_url(self, path: str, expires_in: int) -> str:
        """Generate a short-lived signed download URL; never returns a public URL."""
        try:
            response = self._client.storage.from_(self._bucket).create_signed_url(
                path=path,
                expires_in=expires_in,
            )
        except Exception as exc:
            raise AppError("Failed to issue signed download URL.", status_code=502) from exc

        signed_url = None
        if isinstance(response, dict):
            signed_url = response.get("signedURL") or response.get("signedUrl")
        if not isinstance(signed_url, str) or not signed_url.strip():
            raise AppError("Storage did not return a valid signed URL.", status_code=502)

        parsed = urlparse(signed_url)
        if parsed.scheme not in {"http", "https"}:
            raise AppError("Storage returned an invalid signed URL scheme.", status_code=502)
        return signed_url

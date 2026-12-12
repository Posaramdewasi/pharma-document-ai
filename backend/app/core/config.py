"""Centralized application configuration powered by Pydantic Settings."""

from functools import lru_cache
import json
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _empty_to_none(value: object) -> object:
    """Convert empty or whitespace-only strings to None."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _validate_http_url(url: str, field_name: str, allow_path: bool = False) -> str:
    """Validate that a string is an HTTP(S) URL with a valid network location."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{field_name} must be a valid http:// or https:// URL.")
    if not allow_path and (parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError(f"{field_name} must be an origin URL without path, query, or fragment.")
    return url.rstrip("/")


class Settings(BaseSettings):
    """Application settings loaded from environment variables and backend/.env."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    APP_NAME: str = Field(default="Pharma Document Intelligence API", min_length=1)
    APP_DESCRIPTION: str = Field(
        default="Cloud-based AI document intelligence platform",
        min_length=1,
    )
    APP_VERSION: str = Field(default="1.0.0", min_length=1)
    APP_ENV: Literal["development", "staging", "production", "test"] = "development"
    DEBUG: bool = False
    HOST: str = Field(default="127.0.0.1", min_length=1)
    PORT: int = Field(default=8000, ge=1, le=65535)
    CORS_ORIGINS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173"]
    )

    # Optional during initial setup; validated when provided.
    SUPABASE_URL: str | None = None
    SUPABASE_ANON_KEY: SecretStr | None = Field(default=None, repr=False)
    SUPABASE_SERVICE_ROLE_KEY: SecretStr | None = Field(default=None, repr=False)

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> list[str]:
        """Parse comma-separated or JSON-array CORS origins and validate formats."""
        if value is None:
            return []
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError("CORS_ORIGINS JSON value is invalid.") from exc
                if not isinstance(parsed, list):
                    raise ValueError("CORS_ORIGINS JSON value must be a list of origins.")
                origins = [str(item).strip() for item in parsed if str(item).strip()]
            else:
                origins = [item.strip() for item in raw.split(",") if item.strip()]
        elif isinstance(value, (list, tuple)):
            origins = [str(item).strip() for item in value if str(item).strip()]
        else:
            raise ValueError("CORS_ORIGINS must be a list or comma-separated string.")

        validated: list[str] = []
        for origin in origins:
            if origin == "*":
                validated.append(origin)
            else:
                validated.append(_validate_http_url(origin, "CORS_ORIGINS", allow_path=False))
        return validated

    @field_validator("SUPABASE_URL", mode="before")
    @classmethod
    def validate_supabase_url(cls, value: object) -> str | None:
        """Allow empty/missing SUPABASE_URL in early dev; validate URL format if set."""
        normalized = _empty_to_none(value)
        if normalized is None:
            return None
        if not isinstance(normalized, str):
            raise ValueError("SUPABASE_URL must be a URL string.")
        return _validate_http_url(normalized.strip(), "SUPABASE_URL", allow_path=False)

    @field_validator("SUPABASE_ANON_KEY", "SUPABASE_SERVICE_ROLE_KEY", mode="before")
    @classmethod
    def normalize_empty_secret(cls, value: object) -> object:
        """Convert empty or whitespace-only secret strings to None before wrapping."""
        return _empty_to_none(value)

    @field_validator("SUPABASE_ANON_KEY", "SUPABASE_SERVICE_ROLE_KEY", mode="after")
    @classmethod
    def validate_secret_key(cls, value: SecretStr | None, info) -> SecretStr | None:
        """Reject secret keys containing whitespace without exposing values in errors."""
        if value is None:
            return None
        if any(ch.isspace() for ch in value.get_secret_value()):
            raise ValueError(f"{info.field_name} must not contain whitespace characters.")
        return value


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


settings = get_settings()

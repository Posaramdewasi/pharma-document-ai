"""Centralized application configuration powered by Pydantic Settings."""

from functools import lru_cache
import json
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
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
    SUPABASE_JWT_SECRET: SecretStr | None = Field(default=None, repr=False)
    SUPABASE_JWT_AUDIENCE: str = Field(default="authenticated", min_length=1)
    JWKS_TIMEOUT_SECONDS: float = Field(default=5.0, ge=0.5, le=30.0)
    JWKS_CACHE_TTL_SECONDS: int = Field(default=300, ge=30, le=3600)
    SUPABASE_STORAGE_BUCKET: str = Field(default="pharma-documents", min_length=1)
    SUPABASE_SIGNED_URL_EXPIRES_SECONDS: int = Field(default=300, ge=30, le=3600)

    # Document ingestion & chunking settings
    MAX_UPLOAD_SIZE_BYTES: int = Field(default=25 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    DOCX_MAX_UNCOMPRESSED_BYTES: int = Field(
        default=50 * 1024 * 1024, ge=1024, le=500 * 1024 * 1024
    )
    DOCX_MAX_MEMBER_UNCOMPRESSED_BYTES: int = Field(
        default=20 * 1024 * 1024, ge=1024, le=200 * 1024 * 1024
    )
    DOCX_MAX_COMPRESSION_RATIO: float = Field(default=100.0, ge=1.0, le=1000.0)
    DOCX_MAX_ARCHIVE_ENTRIES: int = Field(default=2000, ge=10, le=50000)
    CHUNK_SIZE_CHARS: int = Field(default=1500, ge=200, le=8000)
    CHUNK_OVERLAP_CHARS: int = Field(default=200, ge=0, le=2000)
    CHUNK_INSERT_BATCH_SIZE: int = Field(default=500, ge=50, le=5000)

    # Background worker retry & concurrency settings
    INGESTION_MAX_ATTEMPTS: int = Field(default=3, ge=1, le=10)
    INGESTION_BASE_RETRY_SECONDS: int = Field(default=30, ge=5, le=3600)
    INGESTION_STALE_PROCESSING_SECONDS: int = Field(default=600, ge=60, le=86400)
    INGESTION_POLL_INTERVAL_SECONDS: float = Field(default=5.0, ge=0.5, le=300.0)

    # Phase 3: Hosted embedding provider (Voyage AI voyage-4-large, 1024-dim)
    VOYAGE_API_KEY: SecretStr | None = Field(default=None, repr=False)
    VOYAGE_API_BASE_URL: str = Field(default="https://api.voyageai.com/v1", min_length=1)
    VOYAGE_EMBEDDING_MODEL: str = Field(default="voyage-4-large", min_length=1)
    VOYAGE_EMBEDDING_DIMENSION: int = Field(default=1024, ge=128, le=2048)
    VOYAGE_EMBEDDING_BATCH_SIZE: int = Field(default=64, ge=1, le=128)
    VOYAGE_TIMEOUT_SECONDS: float = Field(default=30.0, ge=1.0, le=120.0)
    VOYAGE_MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    VOYAGE_RETRY_BASE_SECONDS: float = Field(default=1.0, ge=0.1, le=30.0)

    # Phase 3: Hosted LLM provider abstraction (provider/model not selected yet)
    LLM_PROVIDER: Literal["unconfigured", "openai_compatible"] = "unconfigured"
    LLM_API_KEY: SecretStr | None = Field(default=None, repr=False)
    LLM_BASE_URL: str = Field(default="https://api.openai.com/v1", min_length=1)
    LLM_MODEL: str | None = None
    LLM_TIMEOUT_SECONDS: float = Field(default=30.0, ge=1.0, le=120.0)
    LLM_MAX_RETRIES: int = Field(default=1, ge=0, le=5)
    LLM_RETRY_BASE_SECONDS: float = Field(default=1.0, ge=0.1, le=30.0)
    LLM_TEMPERATURE: float = Field(default=0.0, ge=0.0, le=1.0)
    LLM_MAX_OUTPUT_TOKENS: int = Field(default=2048, ge=64, le=4096)
    LLM_REASONING_EFFORT: Literal["low", "medium", "high"] | None = None

    # Phase 3: Permission-filtered RAG retrieval defaults
    RAG_TOP_K: int = Field(default=6, ge=1, le=20)
    RAG_MIN_SIMILARITY: float = Field(default=0.25, ge=0.0, le=1.0)
    RAG_MAX_CONTEXT_CHARS: int = Field(default=12000, ge=1000, le=50000)
    RAG_HISTORY_MESSAGES: int = Field(default=6, ge=0, le=20)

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

    @field_validator("VOYAGE_API_BASE_URL", "LLM_BASE_URL", mode="before")
    @classmethod
    def validate_provider_base_url(cls, value: object, info) -> str:
        """Validate hosted AI provider base URLs allow http(s) with optional base path."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{info.field_name} must be a non-empty HTTP(S) URL.")
        return _validate_http_url(value.strip(), info.field_name, allow_path=True)

    @field_validator("LLM_MODEL", mode="before")
    @classmethod
    def normalize_llm_model(cls, value: object) -> str | None:
        """Treat empty LLM_MODEL strings as None."""
        normalized = _empty_to_none(value)
        if normalized is None:
            return None
        return str(normalized).strip()

    @field_validator("LLM_REASONING_EFFORT", mode="before")
    @classmethod
    def normalize_llm_reasoning_effort(cls, value: object) -> str | None:
        """Treat empty LLM_REASONING_EFFORT strings as None and normalize casing."""
        normalized = _empty_to_none(value)
        if normalized is None:
            return None
        return str(normalized).strip().lower()

    @field_validator(
        "SUPABASE_ANON_KEY",
        "SUPABASE_SERVICE_ROLE_KEY",
        "SUPABASE_JWT_SECRET",
        "VOYAGE_API_KEY",
        "LLM_API_KEY",
        mode="before",
    )
    @classmethod
    def normalize_empty_secret(cls, value: object) -> object:
        """Convert empty or whitespace-only secret strings to None before wrapping."""
        return _empty_to_none(value)

    @field_validator(
        "SUPABASE_ANON_KEY",
        "SUPABASE_SERVICE_ROLE_KEY",
        "SUPABASE_JWT_SECRET",
        "VOYAGE_API_KEY",
        "LLM_API_KEY",
        mode="after",
    )
    @classmethod
    def validate_secret_key(cls, value: SecretStr | None, info) -> SecretStr | None:
        """Reject secret keys containing whitespace without exposing values in errors."""
        if value is None:
            return None
        if any(ch.isspace() for ch in value.get_secret_value()):
            raise ValueError(f"{info.field_name} must not contain whitespace characters.")
        return value

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> "Settings":
        """Ensure chunk overlap is strictly smaller than chunk size."""
        if self.CHUNK_OVERLAP_CHARS >= self.CHUNK_SIZE_CHARS:
            raise ValueError("CHUNK_OVERLAP_CHARS must be smaller than CHUNK_SIZE_CHARS.")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


settings = get_settings()

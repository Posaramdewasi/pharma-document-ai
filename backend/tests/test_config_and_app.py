"""Tests for centralized configuration and FastAPI startup/endpoints."""

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.core.config import Settings
from app.main import app


def test_settings_start_without_supabase_credentials() -> None:
    """Application settings must load cleanly with no Supabase credentials set."""
    cfg = Settings(_env_file=None)
    assert cfg.APP_NAME == "Pharma Document Intelligence API"
    assert cfg.APP_ENV == "development"
    assert cfg.DEBUG is False
    assert cfg.HOST == "127.0.0.1"
    assert cfg.PORT == 8000
    assert cfg.CORS_ORIGINS == ["http://localhost:5173"]
    assert cfg.SUPABASE_URL is None
    assert cfg.SUPABASE_ANON_KEY is None
    assert cfg.SUPABASE_SERVICE_ROLE_KEY is None


def test_settings_empty_supabase_values_treated_as_none() -> None:
    """Empty Supabase strings in environment must normalize to None."""
    cfg = Settings(
        _env_file=None,
        SUPABASE_URL="   ",
        SUPABASE_ANON_KEY="",
        SUPABASE_SERVICE_ROLE_KEY="  ",
    )
    assert cfg.SUPABASE_URL is None
    assert cfg.SUPABASE_ANON_KEY is None
    assert cfg.SUPABASE_SERVICE_ROLE_KEY is None


def test_settings_parse_comma_separated_cors_origins() -> None:
    """Comma-separated CORS_ORIGINS strings should parse and normalize."""
    cfg = Settings(
        _env_file=None,
        CORS_ORIGINS="http://localhost:5173, https://app.example.com/",
    )
    assert cfg.CORS_ORIGINS == ["http://localhost:5173", "https://app.example.com"]


def test_settings_validate_formats_and_mask_secrets() -> None:
    """Invalid URLs/ports/keys fail validation and secrets never appear in repr or errors."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, SUPABASE_URL="not-a-valid-url")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, PORT=70000)

    secret_with_space = "super_secret_token with_space"
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, SUPABASE_SERVICE_ROLE_KEY=secret_with_space)
    assert secret_with_space not in str(exc_info.value)

    valid_secret = "test_service_role_placeholder_value"
    cfg = Settings(
        _env_file=None,
        SUPABASE_URL="https://example.supabase.co/",
        SUPABASE_ANON_KEY="test_anon_placeholder",
        SUPABASE_SERVICE_ROLE_KEY=valid_secret,
    )
    assert cfg.SUPABASE_URL == "https://example.supabase.co"
    assert valid_secret not in repr(cfg)
    assert valid_secret not in str(cfg)


def test_root_and_health_endpoints_and_no_secrets_exposed() -> None:
    """Verify /, /health, and /openapi.json return HTTP 200 without leaking secrets."""
    client = TestClient(app)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json() == {"message": "Welcome to the Pharma Document Intelligence API"}

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {
        "status": "healthy",
        "service": "Pharma Document Intelligence API",
        "version": "1.0.0",
    }

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    info = openapi_resp.json()["info"]
    assert info["title"] == "Pharma Document Intelligence API"
    assert info["description"] == "Cloud-based AI document intelligence platform"
    assert info["version"] == "1.0.0"

    for payload in (root_resp.text, health_resp.text, openapi_resp.text):
        assert "SUPABASE_SERVICE_ROLE_KEY" not in payload
        assert "SUPABASE_ANON_KEY" not in payload


def test_llm_reasoning_effort_and_output_token_validation() -> None:
    """Verify default output token budget (2048, max 4096) and optional reasoning_effort."""
    default_cfg = Settings(_env_file=None)
    assert default_cfg.LLM_MAX_OUTPUT_TOKENS == 2048
    assert default_cfg.LLM_REASONING_EFFORT is None

    blank_effort = Settings(_env_file=None, LLM_REASONING_EFFORT="   ")
    assert blank_effort.LLM_REASONING_EFFORT is None

    for effort in ("low", "medium", "high", "LOW"):
        cfg = Settings(_env_file=None, LLM_REASONING_EFFORT=effort)
        assert cfg.LLM_REASONING_EFFORT == effort.lower()

    max_cfg = Settings(_env_file=None, LLM_MAX_OUTPUT_TOKENS=4096)
    assert max_cfg.LLM_MAX_OUTPUT_TOKENS == 4096

    with pytest.raises(ValidationError):
        Settings(_env_file=None, LLM_REASONING_EFFORT="extreme")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, LLM_MAX_OUTPUT_TOKENS=4097)

"""Tests for Supabase JWT verification, JWKS error/caching, auth dependencies, and admin audits."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
import httpx
import jwt
from jwt import PyJWKClientConnectionError, PyJWKClientError
import pytest

from app.api.dependencies import (
    _cached_jwt_verifier,
    get_admin_service,
    get_app_settings,
    get_audit_service,
    get_jwt_verifier,
    get_profile_repository,
)
from app.core.config import Settings
from app.core.exceptions import AppError, AuthenticationError, ServiceConfigurationError
from app.core.security import SupabaseJWTVerifier
from app.main import app
from app.models.domain import UserProfile, UserRole
from app.repositories.profiles import SupabaseProfileRepository
from app.services.admin import AdminService
from app.services.audit import AuditService, sanitize_audit_metadata
from tests.conftest import InMemoryAuditRepo, InMemoryProfileRepo, make_test_settings


def _build_rs256_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key, private_key.public_key()


class _FakeJWKClient:
    def __init__(self, public_key=None, *, error: Exception | None = None) -> None:
        self._public_key = public_key
        self._error = error
        self.calls = 0

    def get_signing_key_from_jwt(self, _token: str):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return SimpleNamespace(key=self._public_key)


def _issue_token(
    *,
    sub: str,
    key,
    alg: str = "HS256",
    aud: str = "authenticated",
    iss: str | None = "https://test-project.supabase.co/auth/v1",
    exp_delta: timedelta = timedelta(minutes=15),
    extra_claims: dict | None = None,
    headers: dict | None = None,
) -> str:
    now = datetime.now(timezone.utc)
    payload: dict = {
        "sub": sub,
        "aud": aud,
        "iat": int(now.timestamp()),
        "exp": int((now + exp_delta).timestamp()),
    }
    if iss is not None:
        payload["iss"] = iss
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, key, algorithm=alg, headers=headers)


def test_jwt_verifier_accepts_rs256_via_jwks_and_hs256_and_ignores_client_role() -> None:
    """Valid RS256 and HS256 tokens verify cleanly; client role metadata is ignored."""
    settings = make_test_settings()
    priv_key, pub_key = _build_rs256_keypair()
    verifier = SupabaseJWTVerifier(settings, jwk_client=_FakeJWKClient(pub_key))

    user_id = uuid4()
    rs_token = _issue_token(
        sub=str(user_id),
        key=priv_key,
        alg="RS256",
        extra_claims={"user_metadata": {"role": "admin"}, "email": "scientist@pharma.test"},
    )
    claims = verifier.verify(rs_token)
    assert claims.user_id == user_id
    assert claims.email == "scientist@pharma.test"
    assert not hasattr(claims, "role")

    hs_token = _issue_token(
        sub=str(user_id),
        key=settings.SUPABASE_JWT_SECRET.get_secret_value(),
        alg="HS256",
    )
    hs_claims = verifier.verify(hs_token)
    assert hs_claims.user_id == user_id


def test_jwt_verifier_handles_unknown_kid_and_jwks_network_errors() -> None:
    """Unknown kid raises controlled 401; JWKS network failure raises controlled 503."""
    settings = make_test_settings()
    priv_key, _pub_key = _build_rs256_keypair()
    token = _issue_token(
        sub=str(uuid4()),
        key=priv_key,
        alg="RS256",
        headers={"kid": "forged-or-rotated-kid"},
    )

    bad_kid_verifier = SupabaseJWTVerifier(
        settings,
        jwk_client=_FakeJWKClient(
            error=PyJWKClientError("Unable to find a signing key that matches: forged-or-rotated-kid")
        ),
    )
    with pytest.raises(AuthenticationError) as bad_kid_exc:
        bad_kid_verifier.verify(token)
    assert bad_kid_exc.value.status_code == 401
    assert "forged-or-rotated-kid" not in bad_kid_exc.value.detail

    net_fail_verifier = SupabaseJWTVerifier(
        settings,
        jwk_client=_FakeJWKClient(
            error=PyJWKClientConnectionError("Fail to fetch data from upstream https://secret.internal")
        ),
    )
    with pytest.raises(AppError) as net_exc:
        net_fail_verifier.verify(token)
    assert net_exc.value.status_code == 503
    assert "secret.internal" not in net_exc.value.detail


def test_jwt_verifier_is_cached_and_reuses_jwks_client_across_requests() -> None:
    """get_jwt_verifier reuses the same verifier and JWK client across requests."""
    _cached_jwt_verifier.cache_clear()
    settings = make_test_settings()

    v1 = get_jwt_verifier(settings)
    v2 = get_jwt_verifier(settings)
    assert v1 is v2

    jwk1 = v1._get_jwk_client()  # noqa: SLF001
    jwk2 = v2._get_jwk_client()  # noqa: SLF001
    assert jwk1 is jwk2
    assert jwk1.timeout == settings.JWKS_TIMEOUT_SECONDS
    assert jwk1.jwk_set_cache is not None
    assert jwk1.jwk_set_cache.lifespan == float(settings.JWKS_CACHE_TTL_SECONDS)


def test_jwt_verifier_fails_closed_in_production_without_supabase_url() -> None:
    """Production mode refuses HS256 verification if SUPABASE_URL (issuer) is unset."""
    prod_settings = Settings(
        _env_file=None,
        APP_ENV="production",
        SUPABASE_URL=None,
        SUPABASE_JWT_SECRET="test_hs256_jwt_secret_for_production_fail_closed",
    )
    verifier = SupabaseJWTVerifier(prod_settings)
    hs_token = _issue_token(
        sub=str(uuid4()),
        key=prod_settings.SUPABASE_JWT_SECRET.get_secret_value(),
        alg="HS256",
        iss=None,
    )
    with pytest.raises(ServiceConfigurationError) as exc_info:
        verifier.verify(hs_token)
    assert exc_info.value.status_code == 503


def test_jwt_verifier_rejects_expired_malformed_and_tampered_tokens() -> None:
    """Expired, malformed, alg=none, wrong audience/issuer, and non-UUID sub tokens fail."""
    settings = make_test_settings()
    secret = settings.SUPABASE_JWT_SECRET.get_secret_value()
    verifier = SupabaseJWTVerifier(settings)
    uid = str(uuid4())

    expired = _issue_token(sub=uid, key=secret, exp_delta=timedelta(minutes=-5))
    wrong_aud = _issue_token(sub=uid, key=secret, aud="anon")
    wrong_iss = _issue_token(sub=uid, key=secret, iss="https://evil.example/auth/v1")
    bad_sub = _issue_token(sub="not-a-uuid", key=secret)
    wrong_sig = _issue_token(sub=uid, key="wrong_secret_with_at_least_32_bytes_len")
    alg_none = jwt.encode(
        {"sub": uid, "aud": "authenticated", "exp": 4102444800},
        key="",
        algorithm="none",
    )

    for bad_token in (
        "",
        "   ",
        "not.a.jwt",
        "a b c",
        expired,
        wrong_aud,
        wrong_iss,
        bad_sub,
        wrong_sig,
        alg_none,
    ):
        with pytest.raises(AuthenticationError):
            verifier.verify(bad_token)


def test_auth_and_admin_endpoints_enforce_and_audit_authoritative_db_roles() -> None:
    """DB role overrides JWT metadata; employee 403s on admin routes are audited cleanly."""
    settings = make_test_settings()
    secret = settings.SUPABASE_JWT_SECRET.get_secret_value()
    admin_id = uuid4()
    employee_id = uuid4()
    other_id = uuid4()

    profiles_repo = InMemoryProfileRepo(
        [
            UserProfile(id=admin_id, full_name="QA Admin", role=UserRole.ADMIN),
            UserProfile(id=employee_id, full_name="Lab Analyst", role=UserRole.EMPLOYEE),
            UserProfile(id=other_id, full_name="RA Specialist", role=UserRole.EMPLOYEE),
        ]
    )
    audit_repo = InMemoryAuditRepo()
    audit_service = AuditService(audit_repo)
    admin_service = AdminService(profiles_repo=profiles_repo, audit=audit_service)
    verifier = SupabaseJWTVerifier(settings)

    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_jwt_verifier] = lambda: verifier
    app.dependency_overrides[get_profile_repository] = lambda: profiles_repo
    app.dependency_overrides[get_audit_service] = lambda: audit_service
    app.dependency_overrides[get_admin_service] = lambda: admin_service

    try:
        client = TestClient(app)

        # Missing token -> 401
        assert client.get("/api/v1/auth/me").status_code == 401

        # Unprovisioned user -> 401
        ghost_token = _issue_token(sub=str(uuid4()), key=secret)
        assert (
            client.get(
                "/api/v1/auth/me", headers={"Authorization": f"Bearer {ghost_token}"}
            ).status_code
            == 401
        )

        # Employee token claiming admin in user_metadata must still resolve as employee
        emp_token = _issue_token(
            sub=str(employee_id),
            key=secret,
            extra_claims={"user_metadata": {"role": "admin"}},
        )
        me_resp = client.get(
            "/api/v1/auth/me", headers={"Authorization": f"Bearer {emp_token}"}
        )
        assert me_resp.status_code == 200
        assert me_resp.json()["role"] == "employee"

        # Employee blocked from admin routes and audited exactly once per attempt
        assert (
            client.get(
                "/api/v1/admin/users", headers={"Authorization": f"Bearer {emp_token}"}
            ).status_code
            == 403
        )
        assert (
            client.patch(
                f"/api/v1/admin/users/{other_id}/role",
                json={"role": "admin"},
                headers={"Authorization": f"Bearer {emp_token}"},
            ).status_code
            == 403
        )

        forbidden_entries = [e for e in audit_repo.entries if e.action == "auth.forbidden"]
        assert len(forbidden_entries) == 2
        assert all(e.actor_id == employee_id for e in forbidden_entries)
        assert all(e.resource_type == "admin" for e in forbidden_entries)

        # Audit failure must not mask the 403 Forbidden response
        audit_repo.fail_on_append = True
        assert (
            client.get(
                "/api/v1/admin/users", headers={"Authorization": f"Bearer {emp_token}"}
            ).status_code
            == 403
        )
        audit_repo.fail_on_append = False

        # Admin can list profiles and promote/demote other users
        admin_token = _issue_token(sub=str(admin_id), key=secret)
        list_resp = client.get(
            "/api/v1/admin/users", headers={"Authorization": f"Bearer {admin_token}"}
        )
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 3

        # Cannot demote the last remaining admin
        demote_self = client.patch(
            f"/api/v1/admin/users/{admin_id}/role",
            json={"role": "employee"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert demote_self.status_code == 409

        # Promote employee -> admin
        promote = client.patch(
            f"/api/v1/admin/users/{other_id}/role",
            json={"role": "admin"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert promote.status_code == 200
        assert promote.json()["role"] == "admin"

        actions = [e.action for e in audit_repo.entries]
        assert "admin.users_listed" in actions
        assert "profile.role_updated" in actions
    finally:
        app.dependency_overrides.clear()


def test_audit_metadata_sanitization_strips_secrets_and_content() -> None:
    """Audit sanitizer drops tokens, passwords, and document contents."""
    cleaned = sanitize_audit_metadata(
        {
            "document_id": "abc",
            "password": "secret",
            "access_token": "jwt.payload.sig",
            "chunk_text": "confidential SOP body",
            "nested": {"jwt": "xyz", "safe": 42},
        }
    )
    assert cleaned == {"document_id": "abc", "nested": {"safe": 42}}


def test_supabase_profile_repo_retries_transient_transport_errors_and_stops_at_limit() -> None:
    """SupabaseProfileRepository.get_by_id retries transient transport failures within limit."""
    user_id = uuid4()
    now_iso = datetime(2026, 12, 13, 7, 0, tzinfo=timezone.utc).isoformat()
    attempts = 0

    def _build_query():
        def _execute():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ConnectError("[WinError 10054] socket reset")
            if attempts == 2:
                raise httpx.ReadTimeout("Timed out reading profile")
            return SimpleNamespace(
                data=[
                    {
                        "id": str(user_id),
                        "full_name": "Alice Pharma",
                        "role": "employee",
                        "created_at": now_iso,
                        "updated_at": now_iso,
                    }
                ]
            )

        chain = SimpleNamespace(
            select=lambda *_a: chain,
            eq=lambda *_a: chain,
            limit=lambda *_a: chain,
            execute=_execute,
        )
        return chain

    mock_client = MagicMock()
    mock_client.table.side_effect = lambda _name: _build_query()
    sleeps: list[float] = []
    repo = SupabaseProfileRepository(mock_client, max_transport_retries=2, sleep_fn=sleeps.append)

    profile = repo.get_by_id(user_id)
    assert profile is not None
    assert profile.id == user_id
    assert profile.role == UserRole.EMPLOYEE
    assert attempts == 3
    assert sleeps == [0.5, 1.0]

    # Exhausting max_transport_retries re-raises the transport failure.
    exhausted_attempts = 0

    def _always_fail_query():
        def _execute():
            nonlocal exhausted_attempts
            exhausted_attempts += 1
            raise httpx.WriteError("Persistent transport failure")

        chain = SimpleNamespace(
            select=lambda *_a: chain,
            eq=lambda *_a: chain,
            limit=lambda *_a: chain,
            execute=_execute,
        )
        return chain

    mock_client.table.side_effect = lambda _name: _always_fail_query()
    with pytest.raises(httpx.WriteError):
        repo.get_by_id(user_id)
    assert exhausted_attempts == 3

    # Permanent non-transport errors fail immediately without retry; missing rows stay None.
    perm_attempts = 0

    def _permanent_error_query():
        def _execute():
            nonlocal perm_attempts
            perm_attempts += 1
            raise ValueError("Simulated SQL/API schema error")

        chain = SimpleNamespace(
            select=lambda *_a: chain,
            eq=lambda *_a: chain,
            limit=lambda *_a: chain,
            execute=_execute,
        )
        return chain

    mock_client.table.side_effect = lambda _name: _permanent_error_query()
    with pytest.raises(ValueError):
        repo.get_by_id(user_id)
    assert perm_attempts == 1

    def _empty_query():
        chain = SimpleNamespace(
            select=lambda *_a: chain,
            eq=lambda *_a: chain,
            limit=lambda *_a: chain,
            execute=lambda: SimpleNamespace(data=[]),
        )
        return chain

    mock_client.table.side_effect = lambda _name: _empty_query()
    assert repo.get_by_id(user_id) is None

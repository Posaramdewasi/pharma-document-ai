"""Supabase JWT verification utilities.

Security properties:
- Validates signature, expiration (`exp`), audience (`aud`), issuer (`iss`),
  and UUID `sub` claim.
- Supports Supabase asymmetric JWKS (`RS256`, `ES256`, `EdDSA`) with bounded
  HTTP timeout and key/JWK-set caching, plus optional HS256 secret fallback.
- Fails closed in production if `SUPABASE_URL` (issuer) is missing.
- Maps `PyJWKClientConnectionError` to controlled 503 and `PyJWKClientError`
  (e.g., unknown `kid`) to controlled 401 without exposing upstream details.
- Never trusts client/JWT role metadata (`user_metadata` / `app_metadata`) for
  application authorization; authoritative roles are fetched from `public.profiles`.
- Never logs raw tokens or secrets.
"""

from __future__ import annotations

from typing import Any, Protocol
from uuid import UUID

import jwt
from jwt import InvalidTokenError, PyJWKClient, PyJWKClientConnectionError, PyJWKClientError

from app.core.config import Settings
from app.core.exceptions import AppError, AuthenticationError, ServiceConfigurationError
from app.models.domain import AuthenticatedClaims

ALLOWED_ASYMMETRIC_ALGS = {"RS256", "ES256", "EdDSA"}


class SigningKeyProvider(Protocol):
    """Minimal protocol matching jwt.PyJWKClient for dependency injection."""

    def get_signing_key_from_jwt(self, token: str) -> Any:
        """Return signing key object for the given JWT."""


class SupabaseJWTVerifier:
    """Verifies Supabase Auth access tokens without trusting JWT role claims."""

    def __init__(
        self,
        settings: Settings,
        jwk_client: SigningKeyProvider | None = None,
    ) -> None:
        self._settings = settings
        self._jwk_client = jwk_client

    def _get_jwk_client(self) -> SigningKeyProvider:
        if self._jwk_client is not None:
            return self._jwk_client
        if not self._settings.SUPABASE_URL:
            raise ServiceConfigurationError("SUPABASE_URL is required for JWT verification.")
        jwks_url = f"{self._settings.SUPABASE_URL}/auth/v1/.well-known/jwks.json"
        self._jwk_client = PyJWKClient(
            jwks_url,
            cache_keys=True,
            cache_jwk_set=True,
            lifespan=float(self._settings.JWKS_CACHE_TTL_SECONDS),
            timeout=self._settings.JWKS_TIMEOUT_SECONDS,
        )
        return self._jwk_client

    def verify(self, token: str) -> AuthenticatedClaims:
        """Verify a Supabase JWT and return authenticated subject claims."""
        if self._settings.APP_ENV == "production" and not self._settings.SUPABASE_URL:
            raise ServiceConfigurationError(
                "SUPABASE_URL is required for JWT verification in production."
            )

        if not token or not token.strip() or any(ch.isspace() for ch in token.strip()):
            raise AuthenticationError("Malformed authentication token.")

        clean_token = token.strip()
        try:
            header = jwt.get_unverified_header(clean_token)
        except InvalidTokenError as exc:
            raise AuthenticationError("Malformed authentication token.") from exc

        alg = header.get("alg")
        if not isinstance(alg, str) or alg.lower() == "none":
            raise AuthenticationError("Unsupported or missing token signing algorithm.")

        issuer = (
            f"{self._settings.SUPABASE_URL}/auth/v1"
            if self._settings.SUPABASE_URL
            else None
        )
        required_claims = ["sub", "exp", "aud"]
        if issuer is not None:
            required_claims.append("iss")

        decode_options = {
            "require": required_claims,
            "verify_signature": True,
            "verify_exp": True,
            "verify_aud": True,
            "verify_iss": issuer is not None,
        }

        try:
            if alg == "HS256":
                if self._settings.SUPABASE_JWT_SECRET is None:
                    raise AuthenticationError("Token signing algorithm is not enabled.")
                key: Any = self._settings.SUPABASE_JWT_SECRET.get_secret_value()
                algorithms = ["HS256"]
            elif alg in ALLOWED_ASYMMETRIC_ALGS:
                signing_key = self._get_jwk_client().get_signing_key_from_jwt(clean_token)
                key = signing_key.key
                algorithms = [alg]
            else:
                raise AuthenticationError("Unsupported token signing algorithm.")

            payload = jwt.decode(
                clean_token,
                key=key,
                algorithms=algorithms,
                audience=self._settings.SUPABASE_JWT_AUDIENCE,
                issuer=issuer,
                options=decode_options,
            )
        except PyJWKClientConnectionError as exc:
            raise AppError(
                "Authentication verification service is temporarily unavailable.",
                status_code=503,
            ) from exc
        except PyJWKClientError as exc:
            raise AuthenticationError("Invalid authentication token.") from exc
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError("Authentication token has expired.") from exc
        except InvalidTokenError as exc:
            raise AuthenticationError("Invalid authentication token.") from exc

        sub = payload.get("sub")
        if not isinstance(sub, str):
            raise AuthenticationError("Token missing valid subject claim.")
        try:
            user_id = UUID(sub)
        except ValueError as exc:
            raise AuthenticationError("Token subject is not a valid UUID.") from exc

        email = payload.get("email")
        if email is not None and not isinstance(email, str):
            email = None

        return AuthenticatedClaims(
            user_id=user_id,
            email=email,
            session_id=payload.get("session_id")
            if isinstance(payload.get("session_id"), str)
            else None,
        )

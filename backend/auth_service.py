"""Supabase JWT verification and operator identity helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jwt
from jwt import PyJWKClient

from backend.config import settings


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    email: str
    claims: dict[str, Any]


class AuthService:
    def __init__(self) -> None:
        self._jwks_client: PyJWKClient | None = None

    @property
    def configured(self) -> bool:
        return bool(settings.supabase_url)

    def verify_token(self, token: str) -> AuthenticatedUser:
        if not settings.auth_enabled:
            raise RuntimeError("Authentication is disabled.")
        if not self.configured:
            raise RuntimeError("SUPABASE_URL is missing.")
        if self._jwks_client is None:
            self._jwks_client = PyJWKClient(
                f"{settings.supabase_url}/auth/v1/.well-known/jwks.json",
                cache_keys=True,
            )
        signing_key = self._jwks_client.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256", "ES256", "EdDSA"],
            audience=settings.auth_audience,
            issuer=f"{settings.supabase_url}/auth/v1",
            options={"require": ["exp", "sub"]},
        )
        email = str(claims.get("email") or "").strip().lower()
        if not email:
            raise jwt.InvalidTokenError("JWT does not contain an email claim.")
        return AuthenticatedUser(user_id=str(claims["sub"]), email=email, claims=claims)


auth_service = AuthService()

"""FastAPI authentication and role-authorization dependencies."""
from __future__ import annotations

from typing import Callable

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.auth_service import AuthenticatedUser, auth_service
from backend.operator_service import operator_service

bearer = HTTPBearer(auto_error=False)


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> AuthenticatedUser:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Bearer token required.")
    try:
        return auth_service.verify_token(credentials.credentials)
    except (jwt.PyJWTError, RuntimeError) as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"Invalid authentication token: {exc}") from exc


def current_operator(user: AuthenticatedUser = Depends(current_user)) -> dict:
    try:
        profile = operator_service.ensure_profile(user)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Operator profile unavailable: {exc}") from exc
    if not profile.get("is_active"):
        raise HTTPException(status_code=403, detail="Operator profile is inactive.")
    return profile


def require_roles(*roles: str) -> Callable:
    allowed = {role.upper() for role in roles}
    def dependency(profile: dict = Depends(current_operator)) -> dict:
        if str(profile.get("role", "GUEST")).upper() not in allowed:
            raise HTTPException(status_code=403, detail=f"Required role: {', '.join(sorted(allowed))}")
        return profile
    return dependency

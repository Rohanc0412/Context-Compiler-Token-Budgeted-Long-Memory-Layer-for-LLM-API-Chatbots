"""One server-configured bearer credential per user. Only local demos can omit keys."""

from secrets import compare_digest

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import get_settings

bearer = HTTPBearer(auto_error=False)


def principal(auth: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str | None:
    settings = get_settings()
    if not settings.api_keys and settings.environment == "local":
        return None
    if auth and auth.credentials.isascii():
        for user, token in settings.api_keys.items():
            if compare_digest(auth.credentials, token):
                return user
    raise HTTPException(401, "Valid bearer token required", headers={"WWW-Authenticate": "Bearer"})


def operator(identity: str | None = Depends(principal)):
    if identity is not None and identity not in get_settings().operator_ids:
        raise HTTPException(403, "Operator access required")


def check_owner(user_id: str, identity: str | None):
    if identity is not None and identity != user_id:
        raise HTTPException(403, "User scope mismatch")

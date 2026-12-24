"""Выдача JWT по паролю администратора и проверка Bearer-токенов."""

from datetime import datetime, timedelta, timezone
from hmac import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from service.config import Settings
from service.schemas import LoginRequest

ISSUER = "sol-forecast-service"
bearer = HTTPBearer(auto_error=False)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def unauthorized() -> HTTPException:
    return HTTPException(401, "Invalid credentials or token", headers={"WWW-Authenticate": "Bearer"})


def issue_token(login: LoginRequest, settings: Settings) -> str:
    username_valid = compare_digest(login.username.encode(), settings.admin_username.encode())
    password_valid = compare_digest(
        login.password.encode(), settings.admin_password.get_secret_value().encode()
    )
    if not (username_valid and password_valid):
        raise unauthorized()
    now = datetime.now(timezone.utc)
    return jwt.encode({
        "sub": settings.admin_username,
        "iat": now,
        "exp": now + timedelta(minutes=settings.token_ttl_minutes),
        "iss": ISSUER,
    }, settings.jwt_secret.get_secret_value(), algorithm="HS256")


def require_jwt(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    if credentials is None:
        raise unauthorized()
    try:
        payload = jwt.decode(
            credentials.credentials, settings.jwt_secret.get_secret_value(),
            algorithms=["HS256"], issuer=ISSUER,
            options={"require": ["sub", "exp", "iat", "iss"]},
        )
        if payload["sub"] != settings.admin_username:
            raise unauthorized()
    except jwt.InvalidTokenError as exc:
        raise unauthorized() from exc
    return settings.admin_username

"""JWT authentication, bcrypt password hashing, and RBAC dependency helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.repository import SentinelRepository

logger = get_logger(__name__)

ROLE_VIEWER = "viewer"
ROLE_OPERATOR = "operator"
ROLE_ADMIN = "admin"
VALID_ROLES = frozenset({ROLE_VIEWER, ROLE_OPERATOR, ROLE_ADMIN})
ROLE_LEVEL: dict[str, int] = {
    ROLE_VIEWER: 1,
    ROLE_OPERATOR: 2,
    ROLE_ADMIN: 3,
}

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    """Resolved principal attached to authenticated API requests."""

    username: str
    role: str
    email: str | None = None
    auth_bypassed: bool = False


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
    except Exception:
        return False


def create_access_token(
    *,
    username: str,
    role: str,
    settings: Settings | None = None,
    expires_delta: timedelta | None = None,
) -> str:
    """Generate a signed JWT access token containing subject and role claims."""
    active_settings = settings or get_settings()
    expire_delta = expires_delta or timedelta(minutes=active_settings.jwt_expire_minutes)
    now = datetime.now(UTC)
    payload = {
        "sub": username,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + expire_delta).timestamp()),
    }
    return jwt.encode(
        payload,
        active_settings.jwt_secret_key,
        algorithm=active_settings.jwt_algorithm,
    )


def decode_access_token(token: str, *, settings: Settings | None = None) -> dict[str, object]:
    """Decode and validate a JWT access token."""
    active_settings = settings or get_settings()
    try:
        payload = jwt.decode(
            token,
            active_settings.jwt_secret_key,
            algorithms=[active_settings.jwt_algorithm],
        )
        return dict(payload)
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def ensure_default_users(repo: SentinelRepository, settings: Settings | None = None) -> None:
    """Seed default admin, operator, and viewer accounts if they do not exist."""
    active_settings = settings or get_settings()
    defaults = [
        (
            active_settings.default_admin_username,
            f"{active_settings.default_admin_username}@sentinelpm.local",
            active_settings.default_admin_password,
            ROLE_ADMIN,
        ),
        (
            active_settings.default_operator_username,
            f"{active_settings.default_operator_username}@sentinelpm.local",
            active_settings.default_operator_password,
            ROLE_OPERATOR,
        ),
        (
            active_settings.default_viewer_username,
            f"{active_settings.default_viewer_username}@sentinelpm.local",
            active_settings.default_viewer_password,
            ROLE_VIEWER,
        ),
    ]
    for username, email, password, role in defaults:
        if repo.get_user_by_username(username) is None:
            repo.create_user(
                username=username,
                email=email,
                hashed_password=hash_password(password),
                role=role,
            )
            logger.info("Seeded default %s user %r.", role, username)


def _resolve_active_settings(request: Request) -> Settings:
    app_settings = getattr(request.app.state, "settings", None)
    return app_settings if isinstance(app_settings, Settings) else get_settings()


def get_current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> AuthenticatedUser:
    """Resolve current user from JWT Bearer token when auth is enabled."""
    active_settings = _resolve_active_settings(request)
    if not active_settings.auth_enabled:
        if credentials is not None and credentials.credentials:
            try:
                payload = decode_access_token(credentials.credentials, settings=active_settings)
                return AuthenticatedUser(
                    username=str(payload.get("sub", "system")),
                    role=str(payload.get("role", ROLE_ADMIN)),
                )
            except HTTPException:
                pass
        return AuthenticatedUser(username="system", role=ROLE_ADMIN, auth_bypassed=True)

    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(credentials.credentials, settings=active_settings)
    username = payload.get("sub")
    role = payload.get("role")
    if not isinstance(username, str) or not isinstance(role, str) or role not in VALID_ROLES:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed token claims.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return AuthenticatedUser(username=username, role=role)


def require_roles(*allowed_roles: str) -> Callable[[AuthenticatedUser], AuthenticatedUser]:
    """Dependency factory enforcing RBAC role authorization."""
    allowed_set = set(allowed_roles)

    def _dependency(
        user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    ) -> AuthenticatedUser:
        if user.auth_bypassed:
            return user
        if user.role not in allowed_set:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Insufficient permissions: role {user.role!r} is not in "
                    f"allowed roles {sorted(allowed_set)}."
                ),
            )
        return user

    return _dependency

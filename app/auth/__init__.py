"""Authentication and role-based access control (RBAC) for SentinelPM."""

from app.auth.security import (
    ROLE_ADMIN,
    ROLE_OPERATOR,
    ROLE_VIEWER,
    VALID_ROLES,
    AuthenticatedUser,
    create_access_token,
    decode_access_token,
    ensure_default_users,
    get_current_user,
    hash_password,
    require_roles,
    verify_password,
)

__all__ = [
    "ROLE_ADMIN",
    "ROLE_OPERATOR",
    "ROLE_VIEWER",
    "VALID_ROLES",
    "AuthenticatedUser",
    "create_access_token",
    "decode_access_token",
    "ensure_default_users",
    "get_current_user",
    "hash_password",
    "require_roles",
    "verify_password",
]

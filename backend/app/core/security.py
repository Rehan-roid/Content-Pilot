from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import bcrypt
import jwt

from app.core.config import Settings
from app.core.errors import AuthenticationError

_ALGORITHM = "HS256"


@dataclass(frozen=True)
class TokenPayload:
    """Decoded JWT claims used for request authentication."""

    user_id: str
    email: str
    jti: str
    expires_at: datetime


def generate_id(prefix: str = "") -> str:
    """Generate an opaque URL-safe identifier."""
    token = secrets.token_hex(8)
    return f"{prefix}_{token}" if prefix else token


def generate_oauth_code() -> str:
    """Generate a high-entropy one-time OAuth exchange code."""
    return secrets.token_urlsafe(32)


def _password_digest(password: str) -> bytes:
    """Normalize arbitrary-length UTF-8 passwords before bcrypt hashing."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest().encode("ascii")


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt over a SHA-256 pre-digest."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(_password_digest(password), salt).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not password_hash:
        return False
    encoded_hash = password_hash.encode("ascii")
    try:
        if bcrypt.checkpw(_password_digest(password), encoded_hash):
            return True
        # Support legacy direct-bcrypt hashes up to 72 bytes if seeded externally.
        raw = password.encode("utf-8")
        if len(raw) <= 72 and bcrypt.checkpw(raw, encoded_hash):
            return True
    except ValueError:
        return False
    return False


def create_access_token(
    *,
    user_id: str,
    email: str,
    settings: Settings,
    expires_minutes: int | None = None,
) -> tuple[str, str, datetime]:
    """Create a signed JWT session token and return `(token, jti, expires_at)`."""
    now = datetime.now(UTC)
    ttl = expires_minutes if expires_minutes is not None else settings.access_token_expire_minutes
    expires_at = now + timedelta(minutes=ttl)
    jti = secrets.token_hex(16)
    claims: dict[str, Any] = {
        "sub": user_id,
        "email": email,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(claims, settings.secret_key, algorithm=_ALGORITHM)
    return token, jti, expires_at


def decode_access_token(token: str, settings: Settings) -> TokenPayload:
    """Decode and validate a signed JWT session token."""
    try:
        claims = jwt.decode(token, settings.secret_key, algorithms=[_ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError(
            "Your session has expired. Sign in again.",
            code="token_expired",
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError(
            "Your session isn't valid. Sign in again.",
            code="invalid_token",
        ) from exc

    user_id = claims.get("sub")
    email = claims.get("email")
    jti = claims.get("jti")
    exp = claims.get("exp")
    if (
        not isinstance(user_id, str)
        or not isinstance(email, str)
        or not isinstance(jti, str)
        or not isinstance(exp, (int, float))
    ):
        raise AuthenticationError(
            "Your session isn't valid. Sign in again.",
            code="invalid_token",
        )
    return TokenPayload(
        user_id=user_id,
        email=email,
        jti=jti,
        expires_at=datetime.fromtimestamp(exp, tz=UTC),
    )

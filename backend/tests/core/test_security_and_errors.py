from __future__ import annotations

import pytest

from app.core.config import Settings
from app.core.errors import AuthenticationError
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def test_password_hashing_and_verification() -> None:
    hashed = hash_password("super-secret-password")
    assert hashed != "super-secret-password"
    assert verify_password("super-secret-password", hashed) is True
    assert verify_password("wrong-password", hashed) is False


def test_long_password_over_72_bytes_works_safely() -> None:
    long_pw = "a" * 120
    hashed = hash_password(long_pw)
    assert verify_password(long_pw, hashed) is True
    assert verify_password("a" * 119, hashed) is False


def test_jwt_roundtrip_and_expiry(test_settings: Settings) -> None:
    token, jti, _ = create_access_token(
        user_id="usr_123",
        email="creator@example.com",
        settings=test_settings,
    )
    payload = decode_access_token(token, test_settings)
    assert payload.user_id == "usr_123"
    assert payload.email == "creator@example.com"
    assert payload.jti == jti

    expired_token, _, _ = create_access_token(
        user_id="usr_123",
        email="creator@example.com",
        settings=test_settings,
        expires_minutes=-5,
    )
    with pytest.raises(AuthenticationError) as exc_info:
        decode_access_token(expired_token, test_settings)
    assert exc_info.value.code == "token_expired"

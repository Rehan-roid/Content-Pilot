from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode

import httpx
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AuthenticationError, BadRequestError, ConflictError
from app.core.security import (
    create_access_token,
    decode_access_token,
    generate_id,
    generate_oauth_code,
    hash_password,
    verify_password,
)
from app.db.models import OAuthCode, OAuthState, RevokedToken, User, UserPreferences
from app.db.session import DEMO_USER_ID, ensure_seed_data

logger = logging.getLogger(__name__)


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _display_name_from_email(email: str) -> str:
    local = email.split("@", 1)[0] or "creator"
    parts = [
        part for part in local.replace(".", " ").replace("_", " ").replace("-", " ").split() if part
    ]
    return " ".join(p.capitalize() for p in parts) or "Creator"


class AuthService:
    """Authentication, token lifecycle, and Google OAuth orchestration."""

    def __init__(self, db: Session, settings: Settings) -> None:
        self._db = db
        self._settings = settings

    def register(self, *, name: str, email: str, password: str) -> tuple[str, User]:
        normalized = email.strip().lower()
        existing = self._db.scalar(select(User).where(User.email == normalized))
        if existing is not None:
            raise ConflictError(
                "An account with that email already exists. Try signing in instead.",
                title="Account already exists",
                code="email_already_registered",
            )
        if len(password) < 8:
            raise BadRequestError(
                "Passwords must be at least 8 characters long.",
                title="Password too short",
                code="password_too_short",
            )

        user = self._create_user(
            name=name.strip() or _display_name_from_email(normalized),
            email=normalized,
            password=password,
        )
        token, _, _ = create_access_token(
            user_id=user.id, email=user.email, settings=self._settings
        )
        return token, user

    def login(self, *, email: str, password: str) -> tuple[str, User]:
        normalized = email.strip().lower()
        if not normalized or "@" not in normalized:
            raise BadRequestError(
                "Enter your email address, like you@example.com.",
                title="Invalid email",
                code="invalid_email",
            )
        if len(password) < 8:
            raise AuthenticationError(
                "That email and password don't match.",
                title="Sign in failed",
                code="invalid_credentials",
            )

        user = self._db.scalar(select(User).where(User.email == normalized))
        if user is None:
            if not self._settings.auth_auto_provision_on_login:
                raise AuthenticationError(
                    "That email and password don't match.",
                    title="Sign in failed",
                    code="invalid_credentials",
                )
            user = self._create_user(
                name=_display_name_from_email(normalized),
                email=normalized,
                password=password,
            )
        else:
            if user.password_hash is None:
                raise AuthenticationError(
                    "This account uses Google sign-in. Click Continue with Google.",
                    title="Use Google sign-in",
                    code="oauth_only_account",
                )
            if not verify_password(password, user.password_hash):
                raise AuthenticationError(
                    "That email and password don't match.",
                    title="Sign in failed",
                    code="invalid_credentials",
                )

        token, _, _ = create_access_token(
            user_id=user.id, email=user.email, settings=self._settings
        )
        return token, user

    def start_google_oauth(self) -> str:
        """Build redirect target for starting Google OAuth or dev fallback."""
        now = datetime.now(UTC)
        if self._settings.google_client_id and self._settings.google_client_secret:
            state = generate_oauth_code()
            self._db.add(
                OAuthState(
                    state=state,
                    expires_at=now + timedelta(minutes=10),
                )
            )
            self._db.commit()
            query = urlencode(
                {
                    "client_id": self._settings.google_client_id,
                    "redirect_uri": self._settings.google_redirect_uri,
                    "response_type": "code",
                    "scope": "openid email profile",
                    "state": state,
                    "access_type": "offline",
                    "prompt": "select_account",
                }
            )
            return f"https://accounts.google.com/o/oauth2/v2/auth?{query}"

        if self._settings.allow_dev_google_oauth and self._settings.app_env != "production":
            ensure_seed_data(self._db)
            demo = self._db.scalar(select(User).where(User.id == DEMO_USER_ID))
            if demo is not None:
                one_time = self._issue_one_time_code(demo.id)
                base = self._settings.frontend_url.rstrip("/")
                return f"{base}/auth/callback?{urlencode({'code': one_time})}"

        base = self._settings.frontend_url.rstrip("/")
        return f"{base}/login?error=google"

    async def complete_google_callback(self, *, code: str | None, state: str | None) -> str:
        """Exchange Google authorization code and redirect to frontend with one-time code."""
        frontend_base = self._settings.frontend_url.rstrip("/")
        failed_url = f"{frontend_base}/login?error=google"
        if not code or not state:
            return failed_url

        now = datetime.now(UTC)
        state_row = self._db.scalar(select(OAuthState).where(OAuthState.state == state))
        if state_row is None or _as_utc(state_row.expires_at) <= now:
            return failed_url
        self._db.delete(state_row)
        self._db.commit()

        try:
            async with httpx.AsyncClient(timeout=10.0) as http:
                tok_resp = await http.post(
                    "https://oauth2.googleapis.com/token",
                    data={
                        "code": code,
                        "client_id": self._settings.google_client_id,
                        "client_secret": self._settings.google_client_secret,
                        "redirect_uri": self._settings.google_redirect_uri,
                        "grant_type": "authorization_code",
                    },
                )
                if tok_resp.status_code >= 400:
                    return failed_url
                access_token = tok_resp.json().get("access_token")
                if not access_token:
                    return failed_url

                info_resp = await http.get(
                    "https://www.googleapis.com/oauth2/v2/userinfo",
                    headers={"Authorization": f"Bearer {access_token}"},
                )
                if info_resp.status_code >= 400:
                    return failed_url
                profile = info_resp.json()
        except httpx.HTTPError as exc:
            logger.warning("Google OAuth exchange failed: %s", exc.__class__.__name__)
            return failed_url

        email = str(profile.get("email") or "").strip().lower()
        if not email:
            return failed_url

        name = str(profile.get("name") or _display_name_from_email(email))
        avatar_url = profile.get("picture")
        user = self._db.scalar(select(User).where(User.email == email))
        if user is None:
            user = self._create_user(name=name, email=email, password=None, avatar_url=avatar_url)
        elif avatar_url and user.avatar_url != avatar_url:
            user.avatar_url = str(avatar_url)
            self._db.commit()

        one_time = self._issue_one_time_code(user.id)
        return f"{frontend_base}/auth/callback?{urlencode({'code': one_time})}"

    def exchange_google_code(self, code: str) -> tuple[str, User]:
        """Swap a short-lived one-time code for a CreatorPilot session token."""
        now = datetime.now(UTC)
        row = self._db.scalar(select(OAuthCode).where(OAuthCode.code == code))
        if row is None or row.consumed_at is not None or _as_utc(row.expires_at) <= now:
            raise AuthenticationError(
                "Google sign-in expired or was already used. Try signing in again.",
                title="Invalid sign-in code",
                code="invalid_oauth_code",
            )
        user = self._db.scalar(select(User).where(User.id == row.user_id))
        if user is None:
            raise AuthenticationError(
                "Account not found for that sign-in code.",
                title="Account missing",
                code="user_not_found",
            )
        row.consumed_at = now
        self._db.commit()
        token, _, _ = create_access_token(
            user_id=user.id, email=user.email, settings=self._settings
        )
        return token, user

    def logout(self, token: str | None) -> None:
        """Revoke the provided Bearer token if present and valid."""
        if not token:
            return
        try:
            payload = decode_access_token(token, self._settings)
        except AuthenticationError:
            return
        existing = self._db.scalar(select(RevokedToken).where(RevokedToken.jti == payload.jti))
        if existing is None:
            self._db.add(RevokedToken(jti=payload.jti, expires_at=payload.expires_at))
            self._db.execute(
                delete(RevokedToken).where(RevokedToken.expires_at < datetime.now(UTC))
            )
            self._db.commit()

    def resolve_user(self, token: str | None) -> User:
        """Resolve the caller from a Bearer token.

        Anonymous requests may only fall back to the seeded demo account when the
        environment allows it; production requires an explicit session token.
        """
        if not token:
            if not self._settings.allow_anonymous_demo_user:
                raise AuthenticationError(
                    "Sign in to continue.",
                    title="Sign in required",
                    code="missing_token",
                )
            user = self._db.scalar(select(User).where(User.id == DEMO_USER_ID))
            if user is None:
                ensure_seed_data(self._db)
                user = self._db.scalar(select(User).where(User.id == DEMO_USER_ID))
            if user is None:
                raise AuthenticationError("Demo account unavailable.", code="demo_unavailable")
            return user

        payload = decode_access_token(token, self._settings)
        revoked = self._db.scalar(select(RevokedToken).where(RevokedToken.jti == payload.jti))
        if revoked is not None:
            raise AuthenticationError(
                "You signed out of this session. Sign in again.",
                code="token_revoked",
            )
        user = self._db.scalar(select(User).where(User.id == payload.user_id))
        if user is None:
            raise AuthenticationError(
                "Your account could not be found. Sign in again.",
                code="user_not_found",
            )
        return user

    def _create_user(
        self,
        *,
        name: str,
        email: str,
        password: str | None,
        avatar_url: str | None = None,
    ) -> User:
        user_id = generate_id("usr")
        user = User(
            id=user_id,
            name=name,
            email=email,
            password_hash=hash_password(password) if password is not None else None,
            avatar_url=avatar_url,
            plan="free",
            is_demo=False,
        )
        prefs = UserPreferences(
            id=f"pref_{user_id}",
            user_id=user_id,
            niche="Creator education",
            language="English",
            goal="grow",
            brief_time="07:00",
            email_brief=True,
        )
        self._db.add(user)
        self._db.add(prefs)
        self._db.commit()
        self._db.refresh(user)
        return user

    def _issue_one_time_code(self, user_id: str) -> str:
        code = generate_oauth_code()
        expires = datetime.now(UTC) + timedelta(seconds=self._settings.oauth_code_ttl_seconds)
        self._db.add(OAuthCode(code=code, user_id=user_id, expires_at=expires))
        self._db.commit()
        return code

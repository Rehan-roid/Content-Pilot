from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import QuotaExceededError
from app.core.security import generate_id
from app.db.models import Channel, UsageRecord, User, UserPreferences

UsageKey = Literal["kits", "reviews", "thumbnails", "clips"]

_FREE_LIMITS: dict[UsageKey, int] = {
    "kits": 30,
    "reviews": 10,
    "thumbnails": 30,
    "clips": 3,
}

_USAGE_LABELS: dict[UsageKey, str] = {
    "kits": "Content kits",
    "reviews": "Video reviews",
    "thumbnails": "Thumbnail checks",
    "clips": "Clip jobs",
}


def _current_period_ym(now: datetime | None = None) -> str:
    dt = now or datetime.now(UTC)
    return f"{dt.year:04d}-{dt.month:02d}"


def _next_reset_at(now: datetime | None = None) -> datetime:
    dt = now or datetime.now(UTC)
    if dt.month == 12:
        return datetime(dt.year + 1, 1, 1, 0, 0, 0, tzinfo=UTC)
    return datetime(dt.year, dt.month + 1, 1, 0, 0, 0, tzinfo=UTC)


class AccountService:
    """Account profile, preferences, and monthly usage tracking."""

    def __init__(self, db: Session, settings: Settings) -> None:
        self._db = db
        self._settings = settings

    def get_or_create_preferences(self, user: User) -> UserPreferences:
        prefs = self._db.scalar(select(UserPreferences).where(UserPreferences.user_id == user.id))
        if prefs is None:
            prefs = UserPreferences(
                id=f"pref_{user.id}",
                user_id=user.id,
                niche="Creator education",
                language="English",
                goal="grow",
                brief_time="07:00",
                email_brief=True,
            )
            self._db.add(prefs)
            self._db.commit()
            self._db.refresh(prefs)
        return prefs

    def get_or_create_usage(self, user: User) -> UsageRecord:
        period = _current_period_ym()
        usage = self._db.scalar(
            select(UsageRecord).where(
                UsageRecord.user_id == user.id,
                UsageRecord.period_ym == period,
            )
        )
        if usage is None:
            usage = UsageRecord(
                id=generate_id("usg"),
                user_id=user.id,
                period_ym=period,
            )
            self._db.add(usage)
            self._db.commit()
            self._db.refresh(usage)
        return usage

    def get_account(self, user: User) -> dict[str, Any]:
        prefs = self.get_or_create_preferences(user)
        usage = self.get_or_create_usage(user)
        channel = self._db.scalar(
            select(Channel)
            .where(Channel.user_id == user.id)
            .order_by(desc(Channel.updated_at), desc(Channel.created_at))
        )
        is_pro = user.plan == "pro"
        usage_items = [
            {
                "key": "kits",
                "label": _USAGE_LABELS["kits"],
                "used": usage.kits_used,
                "limit": None if is_pro else _FREE_LIMITS["kits"],
            },
            {
                "key": "reviews",
                "label": _USAGE_LABELS["reviews"],
                "used": usage.reviews_used,
                "limit": None if is_pro else _FREE_LIMITS["reviews"],
            },
            {
                "key": "thumbnails",
                "label": _USAGE_LABELS["thumbnails"],
                "used": usage.thumbnails_used,
                "limit": None if is_pro else _FREE_LIMITS["thumbnails"],
            },
            {
                "key": "clips",
                "label": _USAGE_LABELS["clips"],
                "used": usage.clips_used,
                "limit": None if is_pro else _FREE_LIMITS["clips"],
            },
        ]

        channel_payload: dict[str, Any] | None = None
        if channel is not None:
            channel_payload = {
                "id": channel.id,
                "name": channel.name,
                "handle": channel.handle,
                "niche": channel.niche,
                "language": channel.language,
                "subscribers": channel.subscribers,
                "analytics_connected": channel.analytics_connected,
            }

        return {
            "user": {
                "id": user.id,
                "name": user.name,
                "email": user.email,
                "avatar_url": user.avatar_url,
                "plan": user.plan,
                "created_at": user.created_at,
            },
            "channel": channel_payload,
            "preferences": {
                "niche": prefs.niche,
                "language": prefs.language,
                "goal": prefs.goal,
                "brief_time": prefs.brief_time,
                "email_brief": prefs.email_brief,
            },
            "usage": {
                "resets_at": _next_reset_at(),
                "items": usage_items,
            },
        }

    def update_preferences(
        self,
        user: User,
        *,
        niche: str,
        language: str,
        goal: str,
        brief_time: str,
        email_brief: bool,
    ) -> dict[str, Any]:
        prefs = self.get_or_create_preferences(user)
        prefs.niche = niche.strip()
        prefs.language = language
        prefs.goal = goal
        prefs.brief_time = brief_time
        prefs.email_brief = email_brief

        channels = self._db.scalars(select(Channel).where(Channel.user_id == user.id)).all()
        for ch in channels:
            ch.niche = prefs.niche
            ch.language = prefs.language

        self._db.commit()
        self._db.refresh(prefs)
        return {
            "niche": prefs.niche,
            "language": prefs.language,
            "goal": prefs.goal,
            "brief_time": prefs.brief_time,
            "email_brief": prefs.email_brief,
        }

    def consume_usage(self, user: User, key: UsageKey) -> None:
        usage = self.get_or_create_usage(user)
        field_name = f"{key}_used"
        current = int(getattr(usage, field_name))
        limit = None if user.plan == "pro" else _FREE_LIMITS[key]

        if self._settings.enforce_usage_limits and limit is not None and current >= limit:
            raise QuotaExceededError(
                f"You've reached this month's limit of {limit} {_USAGE_LABELS[key].lower()}.",
                title="Monthly limit reached",
                code="monthly_limit_reached",
            )
        setattr(usage, field_name, current + 1)
        self._db.commit()

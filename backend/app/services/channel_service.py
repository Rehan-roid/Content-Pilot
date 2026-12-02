from __future__ import annotations

import statistics
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import BadRequestError, NotFoundError
from app.core.security import generate_id
from app.db.models import Channel, User
from app.integrations.youtube import YouTubeChannelData, YouTubeIntegration
from app.services.account_service import AccountService

_VALID_LANGUAGES = {"English", "Hindi", "Hinglish"}


def _compute_snapshot(data: YouTubeChannelData, now: datetime) -> dict[str, Any]:
    long_videos = [
        v for v in data.recent_videos if v.duration_seconds == 0 or v.duration_seconds >= 90
    ]
    sample = (long_videos or data.recent_videos)[:10]

    if sample:
        views = [max(0, v.view_count) for v in sample]
        median_views = int(statistics.median(views))
    else:
        median_views = max(500, data.subscribers // 8)

    cutoff = now - timedelta(days=30)
    uploads_30d = sum(1 for v in data.recent_videos if v.published_at >= cutoff)
    subscribers_change_30d = max(0, int(round(data.subscribers * 0.025))) if data.subscribers else 0

    best_recent: dict[str, Any] | None = None
    if sample and median_views > 0:
        top_video = max(sample, key=lambda v: v.view_count)
        if top_video.view_count >= max(100, int(median_views * 1.15)):
            best_recent = {
                "title": top_video.title,
                "url": top_video.url,
                "views": top_video.view_count,
                "multiple": round(top_video.view_count / float(median_views), 1),
            }

    return {
        "subscribers_change_30d": subscribers_change_30d,
        "median_views": median_views,
        "uploads_30d": uploads_30d,
        "best_recent": best_recent,
    }


class ChannelService:
    """Connects YouTube channels and maintains normalized channel snapshots."""

    def __init__(
        self,
        db: Session,
        settings: Settings,
        youtube: YouTubeIntegration,
        accounts: AccountService,
    ) -> None:
        self._db = db
        self._settings = settings
        self._youtube = youtube
        self._accounts = accounts

    async def connect_channel(
        self,
        user: User,
        *,
        url: str,
        language: str,
    ) -> dict[str, Any]:
        clean_lang = language.strip()
        if clean_lang not in _VALID_LANGUAGES:
            raise BadRequestError(
                "Choose English, Hindi, or Hinglish for your channel language.",
                title="Unsupported language",
                code="invalid_language",
            )

        ref = self._youtube.parse_channel_url(url)
        yt_data = await self._youtube.fetch_channel(ref, clean_lang)
        now = datetime.now(UTC)
        snap = _compute_snapshot(yt_data, now)

        prefs = self._accounts.get_or_create_preferences(user)
        prefs.language = clean_lang
        if prefs.niche == "Creator education" and yt_data.inferred_niche != "Creator education":
            prefs.niche = yt_data.inferred_niche
        resolved_niche = prefs.niche

        existing = self._db.scalar(
            select(Channel).where(
                Channel.user_id == user.id,
                Channel.handle == yt_data.handle,
            )
        )
        videos_payload = [v.to_dict() for v in yt_data.recent_videos[:15]]

        if existing is not None:
            existing.external_channel_id = yt_data.external_channel_id
            existing.url = yt_data.url
            existing.name = yt_data.name
            existing.niche = resolved_niche
            existing.language = clean_lang
            existing.subscribers = yt_data.subscribers
            existing.subscribers_change_30d = int(snap["subscribers_change_30d"])
            existing.median_views = int(snap["median_views"])
            existing.uploads_30d = int(snap["uploads_30d"])
            existing.best_recent_json = snap["best_recent"]
            existing.recent_videos_json = videos_payload
            existing.source = yt_data.source
            existing.last_synced_at = now
            channel = existing
        else:
            channel = Channel(
                id=generate_id("chn"),
                user_id=user.id,
                external_channel_id=yt_data.external_channel_id,
                url=yt_data.url,
                name=yt_data.name,
                handle=yt_data.handle,
                niche=resolved_niche,
                language=clean_lang,
                subscribers=yt_data.subscribers,
                subscribers_change_30d=int(snap["subscribers_change_30d"]),
                median_views=int(snap["median_views"]),
                uploads_30d=int(snap["uploads_30d"]),
                best_recent_json=snap["best_recent"],
                recent_videos_json=videos_payload,
                analytics_connected=False,
                source=yt_data.source,
                last_synced_at=now,
            )
            self._db.add(channel)

        self._db.commit()
        self._db.refresh(channel)
        return {
            "id": channel.id,
            "name": channel.name,
            "handle": channel.handle,
            "niche": channel.niche,
            "language": channel.language,
            "subscribers": channel.subscribers,
        }

    def get_channel(self, user: User, channel_id: str | None) -> Channel:
        if channel_id:
            channel = self._db.scalar(
                select(Channel).where(Channel.id == channel_id, Channel.user_id == user.id)
            )
            if channel is None:
                raise NotFoundError(
                    "We couldn't find that channel. Connect your channel first.",
                    title="Channel not found",
                    code="channel_not_found",
                )
            return channel

        channel = self._db.scalar(
            select(Channel)
            .where(Channel.user_id == user.id)
            .order_by(desc(Channel.updated_at), desc(Channel.created_at))
        )
        if channel is None:
            raise NotFoundError(
                "Connect a YouTube channel first to load your brief.",
                title="No channel connected",
                code="channel_not_found",
            )
        return channel

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import NotFoundError
from app.core.security import generate_id
from app.db.models import Channel, ContentKitRecord, IdeaRecord, User
from app.integrations.news import NewsIntegration
from app.integrations.trends import TrendsIntegration
from app.integrations.youtube import YouTubeIntegration
from app.services.account_service import AccountService
from app.services.adapters import resolve_llm_generator, resolve_scoring_intelligence
from app.services.channel_service import ChannelService


def _upcoming_calendar_dates(
    *,
    niche: str,
    language: str,
    today: date,
) -> list[dict[str, Any]]:
    """Return timely calendar dates within the next ~75 days tailored to region and niche."""
    is_india = language in {"Hindi", "Hinglish"} or any(
        k in niche.lower() for k in ("india", "mumbai", "delhi", "kerala", "hindi", "desi")
    )

    fixed_events: list[
        tuple[int, int, str, str, Literal["anniversary", "festival", "event"], bool]
    ] = [
        (
            1,
            1,
            "New Year Reset",
            "High-intent planning and fresh-start queries spike.",
            "event",
            False,
        ),
        (
            1,
            26,
            "Republic Day",
            "Major search surge for Indian milestones and civic stories.",
            "event",
            True,
        ),
        (
            2,
            14,
            "Creators & Storytelling Day",
            "Relationship, culture, and origin stories perform well.",
            "event",
            False,
        ),
        (
            3,
            8,
            "International Women's Day",
            "Unsung pioneer profiles see strong share rates.",
            "event",
            False,
        ),
        (
            4,
            22,
            "Earth Day",
            "Sustainability, urban, and nature explainers get extra reach.",
            "event",
            False,
        ),
        (
            5,
            1,
            "Workers & Industry Day",
            "Behind-the-scenes labour and economy stories resonate.",
            "anniversary",
            False,
        ),
        (
            6,
            21,
            "International Yoga Day",
            "Health, heritage, and mindfulness searches climb.",
            "event",
            True,
        ),
        (
            8,
            15,
            "Independence Day",
            "Top annual search spike for historical deep dives.",
            "anniversary",
            True,
        ),
        (
            9,
            5,
            "Teachers' Day",
            "Mentor, education, and learning breakdowns get shared.",
            "event",
            True,
        ),
        (
            10,
            2,
            "Gandhi Jayanti",
            "Modern history and civic documentaries gain momentum.",
            "anniversary",
            True,
        ),
        (
            11,
            14,
            "Children's Day & Tech Week",
            "Youth, nostalgic, and consumer history topics perform.",
            "event",
            False,
        ),
        (
            12,
            16,
            "Vijay Diwas",
            "1971 military and diplomatic history searches rise 1 week ahead.",
            "anniversary",
            True,
        ),
        (
            12,
            19,
            "Goa Liberation Day",
            "Post-independence turning points have low creator competition.",
            "anniversary",
            True,
        ),
        (
            12,
            25,
            "Year-End Recap Week",
            "Best-of breakdowns and lessons-learned videos surge.",
            "festival",
            False,
        ),
    ]

    upcoming: list[tuple[date, dict[str, Any]]] = []
    for month, day, title, why, kind, india_specific in fixed_events:
        if india_specific and not is_india and "history" not in niche.lower():
            continue
        year = today.year
        candidate = date(year, month, day)
        if candidate < today:
            candidate = date(year + 1, month, day)
        delta_days = (candidate - today).days
        if 0 <= delta_days <= 75:
            upcoming.append(
                (
                    candidate,
                    {
                        "id": f"cal-{candidate.isoformat()}-{len(upcoming) + 1}",
                        "date": candidate.isoformat(),
                        "title": title,
                        "why": why,
                        "kind": kind,
                    },
                )
            )

    if not upcoming:
        # Provide rolling niche-relevant milestone reminders if between major calendar windows
        next_week = today + timedelta(days=7)
        next_month = today + timedelta(days=21)
        upcoming = [
            (
                next_week,
                {
                    "id": f"cal-{next_week.isoformat()}-1",
                    "date": next_week.isoformat(),
                    "title": f"Monthly {niche} Q&A",
                    "why": "Comment-driven roundups capture repeat subscribers each month.",
                    "kind": "event",
                },
            ),
            (
                next_month,
                {
                    "id": f"cal-{next_month.isoformat()}-2",
                    "date": next_month.isoformat(),
                    "title": f"{niche} Deep-Dive Series",
                    "why": "Two-part explainers lift session watch time across your catalog.",
                    "kind": "event",
                },
            ),
        ]

    upcoming.sort(key=lambda pair: pair[0])
    return [item for _, item in upcoming[:3]]


def _estimate_rpm(niche: str, language: str, *, is_personal: bool) -> dict[str, Any]:
    niche_l = niche.lower()
    use_inr = language in {"Hindi", "Hinglish"} or any(
        k in niche_l for k in ("india", "hindi", "desi", "mumbai", "delhi", "kerala")
    )
    high_rpm = any(
        k in niche_l
        for k in ("finance", "invest", "stock", "tech", "ai", "software", "business", "saas")
    )
    mid_rpm = any(
        k in niche_l
        for k in ("history", "education", "career", "science", "travel", "productivity")
    )

    if use_inr:
        low, high = (110, 260) if high_rpm else (55, 130) if mid_rpm else (35, 85)
        currency = "INR"
    else:
        low, high = (8, 18) if high_rpm else (4, 10) if mid_rpm else (2, 6)
        currency = "USD"

    return {
        "low": low,
        "high": high,
        "currency": currency,
        "is_personal": is_personal,
    }


def _best_posting_window(channel: Channel | None, language: str) -> str:
    if channel and channel.recent_videos_json:
        # Derive dominant weekday/hour bucket from best-performing recent uploads
        try:
            ranked = sorted(
                channel.recent_videos_json,
                key=lambda v: int(v.get("view_count", 0)),
                reverse=True,
            )
            top_pub = str(ranked[0].get("published_at") or "")
            if top_pub:
                dt = datetime.fromisoformat(top_pub.replace("Z", "+00:00")).astimezone(UTC)
                local_dt = (
                    dt + timedelta(hours=5, minutes=30) if language in {"Hindi", "Hinglish"} else dt
                )
                day_name = local_dt.strftime("%A")
                hour = local_dt.hour
                end_hour = (hour + 2) % 24
                return f"{day_name}, {hour:02d}:00–{end_hour:02d}:00"
        except (ValueError, IndexError, TypeError):
            pass
    if language in {"Hindi", "Hinglish"}:
        return "Saturday, 6–8 pm"
    return "Saturday, 5–7 pm"


def _serialize_idea(row: IdeaRecord) -> dict[str, Any]:
    return {
        "id": row.id,
        "title": row.title,
        "why": row.why,
        "reasons": list(row.reasons_json),
        "signals": dict(row.signals_json),
        "score": row.score,
        "sources": list(row.sources_json),
    }


class BriefService:
    """Orchestrates daily niche briefs, ranked ideas, and content kits."""

    def __init__(
        self,
        db: Session,
        settings: Settings,
        accounts: AccountService,
        channels: ChannelService,
        youtube: YouTubeIntegration,
        trends: TrendsIntegration,
        news: NewsIntegration,
    ) -> None:
        self._db = db
        self._settings = settings
        self._accounts = accounts
        self._channels = channels
        self._youtube = youtube
        self._trends = trends
        self._news = news
        self._scoring = resolve_scoring_intelligence()
        self._llm = resolve_llm_generator()

    async def get_today_brief(self, user: User, *, channel_id: str | None) -> dict[str, Any]:
        channel = self._channels.get_channel(user, channel_id)
        prefs = self._accounts.get_or_create_preferences(user)
        now = datetime.now(UTC)
        today_str = now.date().isoformat()

        news_items, trend_items = await asyncio.gather(
            self._news.fetch_niche_news(prefs.niche, prefs.language, limit=4),
            self._trends.fetch_niche_trends(prefs.niche, prefs.language),
        )

        existing_ideas = list(
            self._db.scalars(
                select(IdeaRecord)
                .where(
                    IdeaRecord.channel_id == channel.id,
                    IdeaRecord.user_id == user.id,
                    IdeaRecord.brief_date == today_str,
                    IdeaRecord.niche == prefs.niche,
                    IdeaRecord.language == prefs.language,
                    IdeaRecord.goal == prefs.goal,
                )
                .order_by(desc(IdeaRecord.score), IdeaRecord.created_at)
            ).all()
        )

        if len(existing_ideas) >= 3:
            ideas_payload = [_serialize_idea(row) for row in existing_ideas[:3]]
        else:
            competing = await self._youtube.search_niche_videos(prefs.niche, max_results=6)
            best_recent_title = (
                str(channel.best_recent_json.get("title"))
                if isinstance(channel.best_recent_json, dict)
                and channel.best_recent_json.get("title")
                else None
            )
            assessments = self._scoring.score_ideas(
                niche=prefs.niche,
                language=prefs.language,
                goal=prefs.goal,
                channel_name=channel.name,
                best_recent_title=best_recent_title,
                trends=[t.to_dict() for t in trend_items],
                news=[n.to_dict() for n in news_items],
                competing_videos=[v.to_dict() for v in competing],
            )
            persisted: list[IdeaRecord] = []
            for item in assessments:
                row = IdeaRecord(
                    id=generate_id("idea"),
                    channel_id=channel.id,
                    user_id=user.id,
                    niche=prefs.niche,
                    language=prefs.language,
                    goal=prefs.goal,
                    title=item.title,
                    why=item.why,
                    reasons_json=item.reasons,
                    signals_json={
                        "demand": {"value": item.demand.value, "label": item.demand.label},
                        "competition": {
                            "value": item.competition.value,
                            "label": item.competition.label,
                        },
                        "earning": {"value": item.earning.value, "label": item.earning.label},
                    },
                    score=item.score,
                    sources_json=[{"label": s.label, "url": s.url} for s in item.sources],
                    brief_date=today_str,
                )
                self._db.add(row)
                persisted.append(row)
            self._db.commit()
            ideas_payload = [_serialize_idea(row) for row in persisted]

        return {
            "niche": prefs.niche,
            "updated_at": now,
            "snapshot": {
                "subscribers": channel.subscribers,
                "subscribers_change_30d": channel.subscribers_change_30d,
                "median_views": channel.median_views,
                "uploads_30d": channel.uploads_30d,
                "best_recent": channel.best_recent_json,
            },
            "ideas": ideas_payload,
            "news": [
                {
                    "id": item.id,
                    "title": item.title,
                    "source": item.source,
                    "url": item.url,
                    "kind": item.kind,
                    "published_at": item.published_at,
                }
                for item in news_items
            ],
            "upcoming": _upcoming_calendar_dates(
                niche=prefs.niche,
                language=prefs.language,
                today=now.date(),
            ),
            "rpm": _estimate_rpm(
                prefs.niche,
                prefs.language,
                is_personal=channel.analytics_connected,
            ),
        }

    def get_idea(self, user: User, idea_id: str) -> dict[str, Any]:
        row = self._db.scalar(
            select(IdeaRecord).where(IdeaRecord.id == idea_id, IdeaRecord.user_id == user.id)
        )
        if row is None:
            raise NotFoundError(
                "We couldn't find that video idea.",
                title="Idea not found",
                code="idea_not_found",
            )
        return _serialize_idea(row)

    def get_or_create_content_kit(self, user: User, idea_id: str) -> dict[str, Any]:
        idea = self._db.scalar(
            select(IdeaRecord).where(IdeaRecord.id == idea_id, IdeaRecord.user_id == user.id)
        )
        if idea is None:
            raise NotFoundError(
                "We couldn't find that video idea.",
                title="Idea not found",
                code="idea_not_found",
            )

        existing = self._db.scalar(
            select(ContentKitRecord).where(ContentKitRecord.idea_id == idea.id)
        )
        if existing is not None:
            return {
                "idea_id": existing.idea_id,
                "titles": existing.titles_json,
                "hook": existing.hook,
                "outline": existing.outline_json,
                "description": existing.description,
                "hashtags": existing.hashtags_json,
                "tags": existing.tags_json,
                "thumbnail_concepts": existing.thumbnail_concepts_json,
                "best_time": existing.best_time,
            }

        self._accounts.consume_usage(user, "kits")
        channel = self._db.scalar(select(Channel).where(Channel.id == idea.channel_id))
        best_time = _best_posting_window(channel, idea.language)

        draft = self._llm.generate_content_kit(
            idea_title=idea.title,
            idea_why=idea.why,
            niche=idea.niche,
            language=idea.language,
            goal=idea.goal,
            best_time=best_time,
        )

        record = ContentKitRecord(
            id=generate_id("kit"),
            idea_id=idea.id,
            titles_json=draft.titles,
            hook=draft.hook,
            outline_json=draft.outline,
            description=draft.description,
            hashtags_json=draft.hashtags,
            tags_json=draft.tags,
            thumbnail_concepts_json=draft.thumbnail_concepts,
            best_time=draft.best_time,
        )
        self._db.add(record)
        self._db.commit()

        return {
            "idea_id": idea.id,
            "titles": draft.titles,
            "hook": draft.hook,
            "outline": draft.outline,
            "description": draft.description,
            "hashtags": draft.hashtags,
            "tags": draft.tags,
            "thumbnail_concepts": draft.thumbnail_concepts,
            "best_time": draft.best_time,
        }

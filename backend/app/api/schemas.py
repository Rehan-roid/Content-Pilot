from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class SignalSchema(BaseModel):
    value: float = Field(ge=0.0, le=1.0)
    label: Literal["Low", "Medium", "High"]


class SourceSchema(BaseModel):
    label: str
    url: str


class ChannelSchema(BaseModel):
    id: str
    name: str
    handle: str
    niche: str
    language: str
    subscribers: int


class ChannelAccountSchema(ChannelSchema):
    analytics_connected: bool


class UserSchema(BaseModel):
    id: str
    name: str
    email: str
    avatar_url: str | None = None
    plan: Literal["free", "pro"]
    created_at: datetime


class SessionSchema(BaseModel):
    token: str
    user: UserSchema


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1)


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: EmailStr
    password: str = Field(min_length=8, max_length=256)


class GoogleExchangeRequest(BaseModel):
    code: str = Field(min_length=1)


class PreferencesSchema(BaseModel):
    niche: str = Field(min_length=2, max_length=160)
    language: Literal["English", "Hindi", "Hinglish"]
    goal: Literal["grow", "earn", "consistency"]
    brief_time: str = Field(pattern=r"^\d{2}:\d{2}$")
    email_brief: bool


class UsageItemSchema(BaseModel):
    key: Literal["kits", "reviews", "thumbnails", "clips"]
    label: str
    used: int
    limit: int | None


class UsageSchema(BaseModel):
    resets_at: datetime
    items: list[UsageItemSchema]


class AccountSchema(BaseModel):
    user: UserSchema
    channel: ChannelAccountSchema | None
    preferences: PreferencesSchema
    usage: UsageSchema


class ConnectChannelRequest(BaseModel):
    url: str = Field(min_length=2, max_length=512)
    language: Literal["English", "Hindi", "Hinglish"] = "English"


class IdeaSchema(BaseModel):
    id: str
    title: str
    why: str
    reasons: list[str]
    signals: dict[Literal["demand", "competition", "earning"], SignalSchema]
    score: int = Field(ge=0, le=100)
    sources: list[SourceSchema]


class NewsItemSchema(BaseModel):
    id: str
    title: str
    source: str
    url: str
    kind: Literal["news", "blog", "trend"]
    published_at: datetime


class RpmRangeSchema(BaseModel):
    low: int
    high: int
    currency: Literal["INR", "USD"]
    is_personal: bool


class BestRecentVideoSchema(BaseModel):
    title: str
    url: str
    views: int
    multiple: float


class ChannelSnapshotSchema(BaseModel):
    subscribers: int
    subscribers_change_30d: int
    median_views: int
    uploads_30d: int
    best_recent: BestRecentVideoSchema | None


class UpcomingDateSchema(BaseModel):
    id: str
    date: str
    title: str
    why: str
    kind: Literal["anniversary", "festival", "event"]


class TodayBriefSchema(BaseModel):
    niche: str
    updated_at: datetime
    snapshot: ChannelSnapshotSchema
    ideas: list[IdeaSchema]
    news: list[NewsItemSchema]
    upcoming: list[UpcomingDateSchema]
    rpm: RpmRangeSchema


class TitleOptionSchema(BaseModel):
    text: str
    angle: Literal["curiosity", "benefit", "number", "question", "contrarian"]
    score: int = Field(ge=0, le=100)


class ContentKitSchema(BaseModel):
    idea_id: str
    titles: list[TitleOptionSchema]
    hook: str
    outline: list[str]
    description: str
    hashtags: list[str]
    tags: list[str]
    thumbnail_concepts: list[str]
    best_time: str


class JobStartedSchema(BaseModel):
    id: str


class ScorePartSchema(BaseModel):
    key: Literal["hook", "pacing", "packaging", "demand", "quality"]
    label: str
    score: int = Field(ge=0, le=100)
    note: str


class TimedNoteSchema(BaseModel):
    at_s: float
    text: str


class PrioritizedFixSchema(TimedNoteSchema):
    priority: Literal[1, 2, 3]


class DropOffSegmentSchema(BaseModel):
    start_s: float
    end_s: float
    risk: Literal["low", "medium", "high"]
    reason: str
    fix: str | None


class AnalysisResultSchema(BaseModel):
    id: str
    status: Literal["queued", "processing", "done", "failed"]
    progress: float = Field(ge=0.0, le=1.0)
    overall_score: int | None
    duration_s: float
    breakdown: list[ScorePartSchema]
    strengths: list[TimedNoteSchema]
    fixes: list[PrioritizedFixSchema]
    dropoff: list[DropOffSegmentSchema]
    error: str | None


class ThumbnailCheckItemSchema(BaseModel):
    key: Literal["readability", "focus", "text", "face", "contrast", "timestamp"]
    label: str
    status: Literal["pass", "warn", "fail"]
    detail: str


class ThumbnailCheckSchema(BaseModel):
    overall: int = Field(ge=0, le=100)
    checks: list[ThumbnailCheckItemSchema]


class ClipSchema(BaseModel):
    id: str
    start_s: float
    end_s: float
    title: str
    hook: str
    hashtags: list[str]
    score: int = Field(ge=0, le=100)
    rendering_status: Literal["queued", "rendering", "ready", "failed"] = "queued"
    preview_url: str | None = None
    download_url: str | None = None


class ClipsResultSchema(BaseModel):
    id: str
    status: Literal["queued", "processing", "done", "failed"]
    progress: float = Field(ge=0.0, le=1.0)
    clips: list[ClipSchema]
    error: str | None


class HealthSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: Literal["ok", "degraded"]
    database: Literal["ok", "degraded"]
    cache: Literal["ok", "memory_fallback"]
    version: str

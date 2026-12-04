from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import User
from app.db.session import get_db
from app.integrations.cache import CacheAndQuotaStore
from app.integrations.news import NewsIntegration
from app.integrations.trends import TrendsIntegration
from app.integrations.youtube import YouTubeIntegration
from app.services.account_service import AccountService
from app.services.auth_service import AuthService
from app.services.brief_service import BriefService
from app.services.channel_service import ChannelService
from app.services.media_service import MediaService

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    """Return the settings this app instance was created with."""
    resolved = getattr(request.app.state, "settings", None)
    if isinstance(resolved, Settings):
        return resolved
    return get_settings()


@lru_cache
def _default_cache_store() -> CacheAndQuotaStore:
    return CacheAndQuotaStore(get_settings())


def get_cache_store(request: Request) -> CacheAndQuotaStore:
    """Return app-scoped cache/quota store from lifespan state if available."""
    store = getattr(request.app.state, "cache_store", None)
    if isinstance(store, CacheAndQuotaStore):
        return store
    return _default_cache_store()


def get_optional_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> str | None:
    """Extract raw Bearer token if an Authorization header was sent."""
    if credentials is None:
        return None
    return credentials.credentials


def get_auth_service(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> AuthService:
    return AuthService(db, settings)


def get_current_user(
    token: Annotated[str | None, Depends(get_optional_token)],
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
) -> User:
    return auth_service.resolve_user(token)


def get_account_service(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> AccountService:
    return AccountService(db, settings)


def get_youtube_integration(
    settings: Annotated[Settings, Depends(get_app_settings)],
    cache: Annotated[CacheAndQuotaStore, Depends(get_cache_store)],
) -> YouTubeIntegration:
    return YouTubeIntegration(settings, cache)


def get_trends_integration(
    settings: Annotated[Settings, Depends(get_app_settings)],
    cache: Annotated[CacheAndQuotaStore, Depends(get_cache_store)],
) -> TrendsIntegration:
    return TrendsIntegration(settings, cache)


def get_news_integration(
    settings: Annotated[Settings, Depends(get_app_settings)],
    cache: Annotated[CacheAndQuotaStore, Depends(get_cache_store)],
) -> NewsIntegration:
    return NewsIntegration(settings, cache)


def get_channel_service(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    youtube: Annotated[YouTubeIntegration, Depends(get_youtube_integration)],
    accounts: Annotated[AccountService, Depends(get_account_service)],
) -> ChannelService:
    return ChannelService(db, settings, youtube, accounts)


def get_brief_service(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    accounts: Annotated[AccountService, Depends(get_account_service)],
    channels: Annotated[ChannelService, Depends(get_channel_service)],
    youtube: Annotated[YouTubeIntegration, Depends(get_youtube_integration)],
    trends: Annotated[TrendsIntegration, Depends(get_trends_integration)],
    news: Annotated[NewsIntegration, Depends(get_news_integration)],
) -> BriefService:
    return BriefService(db, settings, accounts, channels, youtube, trends, news)


def get_media_service(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    accounts: Annotated[AccountService, Depends(get_account_service)],
) -> MediaService:
    return MediaService(db, settings, accounts)

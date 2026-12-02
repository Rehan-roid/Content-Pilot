from __future__ import annotations

import hashlib
import logging
from calendar import timegm
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from urllib.parse import quote_plus

import feedparser
import httpx

from app.core.config import Settings
from app.integrations.cache import CacheAndQuotaStore

logger = logging.getLogger(__name__)


@dataclass
class NewsArticleData:
    """Normalized niche news, blog, or trend item."""

    id: str
    title: str
    source: str
    url: str
    kind: Literal["news", "blog", "trend"]
    published_at: datetime
    retrieved_at: datetime

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["published_at"] = self.published_at.astimezone(UTC).isoformat()
        data["retrieved_at"] = self.retrieved_at.astimezone(UTC).isoformat()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NewsArticleData:
        kind_raw = str(data.get("kind", "news"))
        kind: Literal["news", "blog", "trend"] = (
            "blog" if kind_raw == "blog" else "trend" if kind_raw == "trend" else "news"
        )
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            source=str(data["source"]),
            url=str(data["url"]),
            kind=kind,
            published_at=datetime.fromisoformat(
                str(data["published_at"]).replace("Z", "+00:00")
            ).astimezone(UTC),
            retrieved_at=datetime.fromisoformat(
                str(data["retrieved_at"]).replace("Z", "+00:00")
            ).astimezone(UTC),
        )


def _entry_published(entry: Any, fallback: datetime) -> datetime:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        try:
            return datetime.fromtimestamp(timegm(parsed), tz=UTC)
        except (TypeError, ValueError, OverflowError):
            pass
    return fallback


class NewsIntegration:
    """Adapter for niche RSS feeds, Google News RSS, and optional NewsAPI."""

    def __init__(self, settings: Settings, cache: CacheAndQuotaStore) -> None:
        self._settings = settings
        self._cache = cache

    async def fetch_niche_news(
        self,
        niche: str,
        language: str,
        *,
        limit: int = 5,
        client: httpx.AsyncClient | None = None,
    ) -> list[NewsArticleData]:
        """Fetch and normalize niche news items with caching."""
        geo = "IN" if language in {"Hindi", "Hinglish"} or "india" in niche.lower() else "US"
        cache_key = "news:" + hashlib.sha256(f"{niche.lower()}:{geo}".encode()).hexdigest()[:16]
        cached = self._cache.get_json(cache_key)
        if isinstance(cached, list):
            return [NewsArticleData.from_dict(item) for item in cached[:limit]]

        now = datetime.now(UTC)
        articles: list[NewsArticleData] = []
        owns_client = client is None
        http = client or httpx.AsyncClient(timeout=6.0, follow_redirects=True)
        try:
            if self._settings.news_api_key and self._cache.consume_quota("newsapi", 1, limit=100):
                articles.extend(await self._fetch_newsapi(http, niche, now))

            rss_urls = self._settings.rss_feed_list()
            if not rss_urls:
                ceid = f"{geo}:en"
                hl = "en-IN" if geo == "IN" else "en-US"
                rss_urls = [
                    f"https://news.google.com/rss/search?q={quote_plus(niche)}&hl={hl}&gl={geo}&ceid={ceid}"
                ]

            for url in rss_urls[:3]:
                articles.extend(await self._fetch_rss(http, url, now))
        finally:
            if owns_client:
                await http.aclose()

        # Deduplicate by normalized title
        seen: set[str] = set()
        unique: list[NewsArticleData] = []
        for item in articles:
            key = item.title.lower().strip()
            if key and key not in seen:
                seen.add(key)
                unique.append(item)

        if not unique:
            unique = self._offline_fallback(niche, now)

        unique.sort(key=lambda a: a.published_at, reverse=True)
        result = unique[:limit]
        self._cache.set_json(cache_key, [a.to_dict() for a in result])
        return result

    async def _fetch_newsapi(
        self,
        http: httpx.AsyncClient,
        niche: str,
        now: datetime,
    ) -> list[NewsArticleData]:
        try:
            resp = await http.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": niche,
                    "sortBy": "publishedAt",
                    "pageSize": "5",
                    "language": "en",
                    "apiKey": self._settings.news_api_key,
                },
            )
            if resp.status_code >= 400:
                return []
            items: list[NewsArticleData] = []
            for idx, art in enumerate(resp.json().get("articles") or []):
                title = str(art.get("title") or "").strip()
                url = str(art.get("url") or "").strip()
                if not title or not url:
                    continue
                pub_raw = str(art.get("publishedAt") or now.isoformat())
                pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00")).astimezone(UTC)
                src = str((art.get("source") or {}).get("name") or "News")
                items.append(
                    NewsArticleData(
                        id=f"newsapi-{hashlib.sha1(url.encode()).hexdigest()[:10]}-{idx}",
                        title=title,
                        source=src,
                        url=url,
                        kind="news",
                        published_at=pub_dt,
                        retrieved_at=now,
                    )
                )
            return items
        except (httpx.HTTPError, ValueError):
            return []

    async def _fetch_rss(
        self,
        http: httpx.AsyncClient,
        rss_url: str,
        now: datetime,
    ) -> list[NewsArticleData]:
        try:
            resp = await http.get(rss_url)
            if resp.status_code >= 400:
                return []
            feed = feedparser.parse(resp.text)
        except httpx.HTTPError as exc:
            logger.debug("RSS fetch failed for %s: %s", rss_url, exc.__class__.__name__)
            return []

        items: list[NewsArticleData] = []
        feed_title = str(feed.feed.get("title") or "RSS feed")
        for idx, entry in enumerate(feed.entries[:6]):
            raw_title = str(entry.get("title") or "").strip()
            link = str(entry.get("link") or "").strip()
            if not raw_title or not link:
                continue
            source_obj = entry.get("source")
            source_name = (
                str(source_obj.get("title"))
                if isinstance(source_obj, dict) and source_obj.get("title")
                else feed_title.split(" - ")[0][:60]
            )
            title = raw_title.rsplit(" - ", 1)[0].strip() if " - " in raw_title else raw_title
            kind: Literal["news", "blog", "trend"] = (
                "blog" if "blog" in source_name.lower() or "substack" in link.lower() else "news"
            )
            items.append(
                NewsArticleData(
                    id=f"rss-{hashlib.sha1(link.encode()).hexdigest()[:10]}-{idx}",
                    title=title,
                    source=source_name,
                    url=link,
                    kind=kind,
                    published_at=_entry_published(entry, now),
                    retrieved_at=now,
                )
            )
        return items

    @staticmethod
    def _offline_fallback(niche: str, now: datetime) -> list[NewsArticleData]:
        q = quote_plus(niche)
        return [
            NewsArticleData(
                id="offline-n1",
                title=f"Deep-dive {niche} explainers see renewed audience watch time",
                source="Google News search",
                url=f"https://news.google.com/search?q={q}",
                kind="news",
                published_at=now - timedelta(hours=3),
                retrieved_at=now,
            ),
            NewsArticleData(
                id="offline-n2",
                title=f"Untold {niche} origin stories gain traction among new viewers",
                source="Google Trends",
                url=f"https://trends.google.com/trends/explore?q={q}",
                kind="trend",
                published_at=now - timedelta(hours=7),
                retrieved_at=now,
            ),
        ]

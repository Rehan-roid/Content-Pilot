from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote_plus

import feedparser
import httpx

from app.core.config import Settings
from app.integrations.cache import CacheAndQuotaStore

logger = logging.getLogger(__name__)


@dataclass
class TrendSignalData:
    """Normalized trend/search query signal with source provenance."""

    topic: str
    interest_score: float
    related_queries: list[str]
    url: str
    source: str
    retrieved_at: datetime

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["retrieved_at"] = self.retrieved_at.astimezone(UTC).isoformat()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrendSignalData:
        raw_dt = str(data["retrieved_at"])
        return cls(
            topic=str(data["topic"]),
            interest_score=float(data["interest_score"]),
            related_queries=[str(q) for q in data.get("related_queries", [])],
            url=str(data["url"]),
            source=str(data["source"]),
            retrieved_at=datetime.fromisoformat(raw_dt.replace("Z", "+00:00")).astimezone(UTC),
        )


class TrendsIntegration:
    """Adapter for YouTube search suggestions and Google Trends RSS."""

    def __init__(self, settings: Settings, cache: CacheAndQuotaStore) -> None:
        self._settings = settings
        self._cache = cache

    async def fetch_niche_trends(
        self,
        niche: str,
        language: str,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> list[TrendSignalData]:
        """Return live search/trend topics for `niche` with provenance."""
        geo = "IN" if language in {"Hindi", "Hinglish"} or "india" in niche.lower() else "US"
        cache_key = "trends:" + hashlib.sha256(f"{niche.lower()}:{geo}".encode()).hexdigest()[:16]
        cached = self._cache.get_json(cache_key)
        if isinstance(cached, list):
            return [TrendSignalData.from_dict(item) for item in cached]

        now = datetime.now(UTC)
        signals: list[TrendSignalData] = []
        owns_client = client is None
        http = client or httpx.AsyncClient(timeout=6.0, follow_redirects=True)
        try:
            suggestions = await self._fetch_youtube_suggestions(http, niche, geo)
            for idx, term in enumerate(suggestions[:6]):
                signals.append(
                    TrendSignalData(
                        topic=term,
                        interest_score=round(max(0.45, 0.9 - idx * 0.08), 2),
                        related_queries=suggestions[:4],
                        url=f"https://trends.google.com/trends/explore?q={quote_plus(term)}&geo={geo}",
                        source="youtube_autocomplete",
                        retrieved_at=now,
                    )
                )

            rss_topics = await self._fetch_google_trends_rss(http, geo)
            niche_words = {w.lower() for w in niche.split() if len(w) > 2}
            for item in rss_topics:
                if any(w in item.lower() for w in niche_words):
                    signals.append(
                        TrendSignalData(
                            topic=item,
                            interest_score=0.84,
                            related_queries=[niche, item],
                            url=f"https://trends.google.com/trending?geo={geo}",
                            source="google_trends_rss",
                            retrieved_at=now,
                        )
                    )
        finally:
            if owns_client:
                await http.aclose()

        if not signals:
            signals = self._offline_fallback(niche, geo, now)

        self._cache.set_json(cache_key, [s.to_dict() for s in signals])
        return signals

    async def _fetch_youtube_suggestions(
        self,
        http: httpx.AsyncClient,
        niche: str,
        geo: str,
    ) -> list[str]:
        queries: list[str] = []
        for prefix in (f"{niche} ", f"why {niche} ", f"how {niche} "):
            try:
                resp = await http.get(
                    "https://suggestqueries.google.com/complete/search",
                    params={"client": "firefox", "ds": "yt", "gl": geo, "q": prefix.strip()},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list) and len(data) > 1 and isinstance(data[1], list):
                        for item in data[1]:
                            text = str(item).strip()
                            if text and text.lower() not in {q.lower() for q in queries}:
                                queries.append(text)
            except (httpx.HTTPError, ValueError):
                continue
        return queries

    async def _fetch_google_trends_rss(self, http: httpx.AsyncClient, geo: str) -> list[str]:
        try:
            resp = await http.get(f"https://trends.google.com/trending/rss?geo={geo}")
            if resp.status_code >= 400:
                return []
            feed = feedparser.parse(resp.text)
            return [
                str(entry.get("title", "")).strip()
                for entry in feed.entries[:15]
                if entry.get("title")
            ]
        except httpx.HTTPError as exc:
            logger.debug("Google Trends RSS unavailable: %s", exc.__class__.__name__)
            return []

    @staticmethod
    def _offline_fallback(niche: str, geo: str, now: datetime) -> list[TrendSignalData]:
        base = niche.strip() or "creator growth"
        return [
            TrendSignalData(
                topic=f"Why {base} is changing right now",
                interest_score=0.82,
                related_queries=[f"{base} explained", f"{base} mistakes", f"{base} guide"],
                url=f"https://trends.google.com/trends/explore?q={quote_plus(base)}&geo={geo}",
                source="offline_trend_seed",
                retrieved_at=now,
            ),
            TrendSignalData(
                topic=f"Common {base} myths beginners believe",
                interest_score=0.71,
                related_queries=[f"{base} myths", f"{base} breakdown"],
                url=f"https://trends.google.com/trends/explore?q={quote_plus(base)}&geo={geo}",
                source="offline_trend_seed",
                retrieved_at=now,
            ),
            TrendSignalData(
                topic=f"What the best {base} creators do differently",
                interest_score=0.66,
                related_queries=[f"{base} tips", f"{base} strategy"],
                url=f"https://trends.google.com/trends/explore?q={quote_plus(base)}&geo={geo}",
                source="offline_trend_seed",
                retrieved_at=now,
            ),
        ]

from __future__ import annotations

import httpx
import pytest

from app.core.config import Settings
from app.core.errors import BadRequestError, NotFoundError
from app.integrations.cache import CacheAndQuotaStore
from app.integrations.news import NewsIntegration
from app.integrations.trends import TrendsIntegration
from app.integrations.youtube import YouTubeIntegration


def test_parse_channel_url_variants(test_settings: Settings) -> None:
    cache = CacheAndQuotaStore(test_settings)
    yt = YouTubeIntegration(test_settings, cache)

    assert yt.parse_channel_url("@indianhistory").identifier == "@indianhistory"
    assert yt.parse_channel_url("youtube.com/@CreatorPilot").kind == "handle"
    assert (
        yt.parse_channel_url("https://www.youtube.com/channel/UC_x5XG1OV2P6uZZ5FSM9Ttw").kind
        == "channel_id"
    )
    assert yt.parse_channel_url("https://m.youtube.com/c/MyChannel").kind == "custom"

    with pytest.raises(BadRequestError):
        yt.parse_channel_url("https://example.com/not-youtube")


@pytest.mark.anyio
async def test_youtube_api_v3_channel_fetch_and_404(test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"youtube_api_key": "fake-api-key"})
    cache = CacheAndQuotaStore(settings)
    yt = YouTubeIntegration(settings, cache)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/channels"):
            if request.url.params.get("forHandle") == "@missing":
                return httpx.Response(200, json={"items": []})
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "UCtest123",
                            "snippet": {
                                "title": "Mumbai Chronicles",
                                "customUrl": "@mumbaichronicles",
                                "description": "Indian history stories",
                            },
                            "statistics": {"subscriberCount": "48200"},
                            "contentDetails": {"relatedPlaylists": {"uploads": "UUtest123"}},
                        }
                    ]
                },
            )
        if request.url.path.endswith("/playlistItems"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"contentDetails": {"videoId": "vid1"}},
                        {"contentDetails": {"videoId": "vid2"}},
                    ]
                },
            )
        if request.url.path.endswith("/videos"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "vid1",
                            "snippet": {
                                "title": "The trains that built Mumbai",
                                "publishedAt": "2026-11-20T12:00:00Z",
                                "tags": ["mumbai", "indian history"],
                                "description": "History of suburban rail",
                            },
                            "statistics": {
                                "viewCount": "29400",
                                "likeCount": "1400",
                                "commentCount": "120",
                            },
                            "contentDetails": {"duration": "PT11M20S"},
                        },
                        {
                            "id": "vid2",
                            "snippet": {
                                "title": "Old Bombay Docks",
                                "publishedAt": "2026-11-10T12:00:00Z",
                                "tags": ["history"],
                                "description": "Dockyard origins",
                            },
                            "statistics": {
                                "viewCount": "9000",
                                "likeCount": "400",
                                "commentCount": "35",
                            },
                            "contentDetails": {"duration": "PT8M45S"},
                        },
                    ]
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        channel = await yt.fetch_channel(
            yt.parse_channel_url("@mumbaichronicles"),
            "Hinglish",
            client=client,
        )
        assert channel.external_channel_id == "UCtest123"
        assert channel.subscribers == 48200
        assert channel.inferred_niche == "Indian history"
        assert len(channel.recent_videos) == 2
        assert channel.recent_videos[0].duration_seconds == 680
        assert cache.get_quota_usage("youtube") == 5

        with pytest.raises(NotFoundError) as exc_info:
            await yt.fetch_channel(yt.parse_channel_url("@missing"), "English", client=client)
        assert exc_info.value.code == "channel_not_found"


@pytest.mark.anyio
async def test_news_and_trends_rss_parsing(test_settings: Settings) -> None:
    cache = CacheAndQuotaStore(test_settings)
    news = NewsIntegration(test_settings, cache)
    trends = TrendsIntegration(test_settings, cache)

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Indian Heritage Digest</title>
        <item>
          <title>Fort District Heritage Walk Announced - City Press</title>
          <link>https://example.com/news/fort-walk</link>
          <pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate>
        </item>
      </channel>
    </rss>"""

    def handler(request: httpx.Request) -> httpx.Response:
        if "suggestqueries.google.com" in str(request.url):
            return httpx.Response(
                200, json=["indian history", ["indian history dabbawala", "mumbai history"]]
            )
        if "trends.google.com" in str(request.url) or "news.google.com" in str(request.url):
            return httpx.Response(200, text=rss_xml)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        articles = await news.fetch_niche_news("Indian history", "Hinglish", client=client)
        assert len(articles) >= 1
        assert articles[0].title == "Fort District Heritage Walk Announced"

        trend_list = await trends.fetch_niche_trends("Indian history", "Hinglish", client=client)
        assert len(trend_list) >= 2
        assert any("dabbawala" in item.topic for item in trend_list)

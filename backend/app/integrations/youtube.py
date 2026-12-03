from __future__ import annotations

import hashlib
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from html import unescape
from typing import Any, Literal

import httpx

from app.core.config import Settings
from app.core.errors import BadRequestError, NotFoundError
from app.integrations.cache import CacheAndQuotaStore

logger = logging.getLogger(__name__)

_CHANNEL_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.|m\.)?youtube\.com/"
    r"(?:(@[\w.-]+)|channel/([\w-]+)|c/([\w.-]+)|user/([\w.-]+))/?(?:\?.*)?$|"
    r"^(@[\w.-]+)$",
    re.IGNORECASE,
)
_ISO_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)
_COMPACT_NUM_RE = re.compile(r"([\d.,]+)\s*([KMB])?", re.IGNORECASE)

_ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
    "media": "http://search.yahoo.com/mrss/",
}

_NICHE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Personal finance", ("finance", "invest", "stock", "tax", "money", "mutual fund", "sip")),
    ("Tech & AI", ("ai", "software", "coding", "python", "tech", "gadget", "review", "app")),
    ("Indian history", ("history", "empire", "mughal", "maratha", "india", "ancient", "heritage")),
    ("Travel & culture", ("travel", "trip", "vlog", "temple", "city", "food", "street")),
    ("Productivity & career", ("productivity", "career", "study", "habit", "interview", "job")),
    ("Fitness & health", ("workout", "fitness", "diet", "protein", "health", "gym", "yoga")),
    ("Gaming", ("gaming", "gameplay", "minecraft", "valorant", "esports", "fps")),
]


@dataclass(frozen=True)
class ParsedChannelRef:
    """Normalized reference to a YouTube channel."""

    kind: Literal["handle", "channel_id", "custom", "user"]
    identifier: str
    canonical_url: str


@dataclass
class YouTubeVideoData:
    """Normalized public video metadata with provenance timestamp."""

    video_id: str
    title: str
    url: str
    published_at: datetime
    view_count: int
    like_count: int
    comment_count: int
    duration_seconds: int
    tags: list[str]
    description: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["published_at"] = self.published_at.astimezone(UTC).isoformat()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> YouTubeVideoData:
        published_raw = data["published_at"]
        published = (
            datetime.fromisoformat(published_raw.replace("Z", "+00:00"))
            if isinstance(published_raw, str)
            else published_raw
        )
        return cls(
            video_id=str(data["video_id"]),
            title=str(data["title"]),
            url=str(data["url"]),
            published_at=published.astimezone(UTC),
            view_count=int(data.get("view_count", 0)),
            like_count=int(data.get("like_count", 0)),
            comment_count=int(data.get("comment_count", 0)),
            duration_seconds=int(data.get("duration_seconds", 0)),
            tags=[str(t) for t in data.get("tags", [])],
            description=str(data.get("description", "")),
        )


@dataclass
class YouTubeChannelData:
    """Normalized channel and recent video set retrieved from YouTube or fallback."""

    external_channel_id: str | None
    name: str
    handle: str
    url: str
    subscribers: int
    recent_videos: list[YouTubeVideoData]
    inferred_niche: str
    source: str
    retrieved_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "external_channel_id": self.external_channel_id,
            "name": self.name,
            "handle": self.handle,
            "url": self.url,
            "subscribers": self.subscribers,
            "recent_videos": [v.to_dict() for v in self.recent_videos],
            "inferred_niche": self.inferred_niche,
            "source": self.source,
            "retrieved_at": self.retrieved_at.astimezone(UTC).isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> YouTubeChannelData:
        retrieved_raw = str(data["retrieved_at"])
        retrieved_at = datetime.fromisoformat(retrieved_raw.replace("Z", "+00:00")).astimezone(UTC)
        return cls(
            external_channel_id=data.get("external_channel_id"),
            name=str(data["name"]),
            handle=str(data["handle"]),
            url=str(data["url"]),
            subscribers=int(data.get("subscribers", 0)),
            recent_videos=[YouTubeVideoData.from_dict(v) for v in data.get("recent_videos", [])],
            inferred_niche=str(data.get("inferred_niche", "Creator education")),
            source=str(data.get("source", "youtube")),
            retrieved_at=retrieved_at,
        )


def parse_iso_duration(value: str) -> int:
    """Parse an ISO-8601 duration string like `PT12M34S` into total seconds."""
    match = _ISO_DURATION_RE.match(value or "")
    if not match:
        return 0
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _parse_compact_count(raw: str) -> int:
    match = _COMPACT_NUM_RE.search(raw)
    if not match:
        return 0
    num = float(match.group(1).replace(",", ""))
    suffix = (match.group(2) or "").upper()
    scale = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}.get(suffix, 1)
    return int(num * scale)


def _infer_niche(videos: list[YouTubeVideoData], name: str, description: str = "") -> str:
    corpus = " ".join(
        [name, description, *[v.title for v in videos], *[" ".join(v.tags) for v in videos]]
    ).lower()
    best_niche = "Creator education"
    best_hits = 0
    for niche, keywords in _NICHE_KEYWORDS:
        hits = sum(1 for kw in keywords if kw in corpus)
        if hits > best_hits:
            best_hits = hits
            best_niche = niche
    return best_niche


class YouTubeIntegration:
    """Adapter for YouTube Data API v3, public YouTube feeds, and offline fallback."""

    _API_BASE = "https://www.googleapis.com/youtube/v3"

    def __init__(self, settings: Settings, cache: CacheAndQuotaStore) -> None:
        self._settings = settings
        self._cache = cache

    def parse_channel_url(self, raw_url: str) -> ParsedChannelRef:
        """Validate and parse a YouTube channel link or `@handle`."""
        cleaned = raw_url.strip()
        match = _CHANNEL_URL_RE.match(cleaned)
        if not match:
            raise BadRequestError(
                "Paste your channel link, like youtube.com/@yourname, or just @yourname.",
                title="Invalid channel link",
                code="invalid_channel_url",
            )
        handle_full, channel_id, custom, user, bare_handle = match.groups()
        if handle_full or bare_handle:
            raw_handle = handle_full or bare_handle
            handle = raw_handle if raw_handle.startswith("@") else f"@{raw_handle}"
            return ParsedChannelRef(
                kind="handle",
                identifier=handle,
                canonical_url=f"https://www.youtube.com/{handle}",
            )
        if channel_id:
            return ParsedChannelRef(
                kind="channel_id",
                identifier=channel_id,
                canonical_url=f"https://www.youtube.com/channel/{channel_id}",
            )
        if custom:
            return ParsedChannelRef(
                kind="custom",
                identifier=custom,
                canonical_url=f"https://www.youtube.com/c/{custom}",
            )
        return ParsedChannelRef(
            kind="user",
            identifier=user,
            canonical_url=f"https://www.youtube.com/user/{user}",
        )

    async def fetch_channel(
        self,
        ref: ParsedChannelRef,
        language: str,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> YouTubeChannelData:
        """Fetch normalized channel stats and recent videos with caching and provenance."""
        cache_key = f"yt:channel:{ref.kind}:{ref.identifier.lower()}"
        cached = self._cache.get_json(cache_key)
        if isinstance(cached, dict):
            return YouTubeChannelData.from_dict(cached)

        owns_client = client is None
        http = client or httpx.AsyncClient(timeout=8.0, follow_redirects=True)
        try:
            if self._settings.youtube_api_key and self._cache.consume_quota("youtube", 3):
                data = await self._fetch_via_api(http, ref, language)
            else:
                data = await self._fetch_via_public(http, ref, language)
            self._cache.set_json(cache_key, data.to_dict())
            return data
        finally:
            if owns_client:
                await http.aclose()

    async def _fetch_via_api(
        self,
        http: httpx.AsyncClient,
        ref: ParsedChannelRef,
        language: str,
    ) -> YouTubeChannelData:
        params: dict[str, str] = {
            "part": "snippet,statistics,contentDetails",
            "key": self._settings.youtube_api_key,
        }
        if ref.kind == "handle":
            params["forHandle"] = ref.identifier
        elif ref.kind == "channel_id":
            params["id"] = ref.identifier
        elif ref.kind == "user":
            params["forUsername"] = ref.identifier
        else:
            # Custom `/c/` URL fallback via public resolution or search
            return await self._fetch_via_public(http, ref, language)

        try:
            resp = await http.get(f"{self._API_BASE}/channels", params=params)
        except httpx.HTTPError as exc:
            logger.warning("YouTube Data API network error: %s", exc.__class__.__name__)
            return await self._fetch_via_public(http, ref, language)

        if resp.status_code == 404:
            raise NotFoundError(
                "That channel link doesn't exist.",
                title="Channel not found",
                code="channel_not_found",
            )
        if resp.status_code >= 400:
            logger.warning("YouTube Data API status %s; trying public fallback", resp.status_code)
            return await self._fetch_via_public(http, ref, language)

        payload = resp.json()
        items = payload.get("items") or []
        if not items:
            raise NotFoundError(
                "That channel link doesn't exist.",
                title="Channel not found",
                code="channel_not_found",
            )

        channel_item = items[0]
        channel_id = str(channel_item["id"])
        snippet = channel_item.get("snippet") or {}
        stats = channel_item.get("statistics") or {}
        uploads_id = (
            (channel_item.get("contentDetails") or {}).get("relatedPlaylists", {}).get("uploads")
        )

        recent_videos: list[YouTubeVideoData] = []
        if uploads_id and self._cache.consume_quota("youtube", 2):
            recent_videos = await self._fetch_playlist_videos(http, uploads_id)

        title = str(snippet.get("title") or ref.identifier)
        custom_url = str(snippet.get("customUrl") or ref.identifier)
        handle = custom_url if custom_url.startswith("@") else f"@{custom_url.lstrip('@')}"
        subscribers = int(stats.get("subscriberCount") or 0)
        description = str(snippet.get("description") or "")

        return YouTubeChannelData(
            external_channel_id=channel_id,
            name=title,
            handle=handle,
            url=ref.canonical_url,
            subscribers=subscribers,
            recent_videos=recent_videos,
            inferred_niche=_infer_niche(recent_videos, title, description),
            source="youtube_data_api_v3",
            retrieved_at=datetime.now(UTC),
        )

    async def _fetch_playlist_videos(
        self, http: httpx.AsyncClient, playlist_id: str
    ) -> list[YouTubeVideoData]:
        try:
            pl_resp = await http.get(
                f"{self._API_BASE}/playlistItems",
                params={
                    "part": "contentDetails",
                    "playlistId": playlist_id,
                    "maxResults": "15",
                    "key": self._settings.youtube_api_key,
                },
            )
            if pl_resp.status_code >= 400:
                return []
            video_ids = [
                str(item["contentDetails"]["videoId"])
                for item in pl_resp.json().get("items") or []
                if item.get("contentDetails", {}).get("videoId")
            ]
            if not video_ids:
                return []

            vid_resp = await http.get(
                f"{self._API_BASE}/videos",
                params={
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(video_ids),
                    "key": self._settings.youtube_api_key,
                },
            )
            if vid_resp.status_code >= 400:
                return []
            videos: list[YouTubeVideoData] = []
            for v in vid_resp.json().get("items") or []:
                snip = v.get("snippet") or {}
                vstats = v.get("statistics") or {}
                cd = v.get("contentDetails") or {}
                pub_raw = str(snip.get("publishedAt") or datetime.now(UTC).isoformat())
                pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00")).astimezone(UTC)
                vid = str(v["id"])
                videos.append(
                    YouTubeVideoData(
                        video_id=vid,
                        title=str(snip.get("title") or "Untitled video"),
                        url=f"https://www.youtube.com/watch?v={vid}",
                        published_at=pub_dt,
                        view_count=int(vstats.get("viewCount") or 0),
                        like_count=int(vstats.get("likeCount") or 0),
                        comment_count=int(vstats.get("commentCount") or 0),
                        duration_seconds=parse_iso_duration(str(cd.get("duration") or "")),
                        tags=[str(t) for t in (snip.get("tags") or [])[:15]],
                        description=str(snip.get("description") or "")[:400],
                    )
                )
            return videos
        except (httpx.HTTPError, KeyError, ValueError):
            return []

    async def _fetch_via_public(
        self,
        http: httpx.AsyncClient,
        ref: ParsedChannelRef,
        language: str,
    ) -> YouTubeChannelData:
        now = datetime.now(UTC)
        try:
            resp = await http.get(
                ref.canonical_url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; CreatorPilot/1.0)"},
            )
            if resp.status_code == 404:
                raise NotFoundError(
                    "That channel link doesn't exist.",
                    title="Channel not found",
                    code="channel_not_found",
                )
            if resp.status_code < 400:
                html = resp.text
                title_match = re.search(
                    r'<meta\s+property="og:title"\s+content="([^"]+)"',
                    html,
                )
                channel_id_match = re.search(
                    r'"externalId":"(UC[\w-]+)"|channel_id=(UC[\w-]+)',
                    html,
                )
                sub_match = re.search(r'"subscriberCountText":\{"simpleText":"([^"]+)"', html)
                name = (
                    unescape(title_match.group(1)).strip()
                    if title_match
                    else ref.identifier.lstrip("@").replace("-", " ").title()
                )
                ext_id = (
                    (channel_id_match.group(1) or channel_id_match.group(2))
                    if channel_id_match
                    else (ref.identifier if ref.kind == "channel_id" else None)
                )
                subscribers = _parse_compact_count(sub_match.group(1)) if sub_match else 0
                recent_videos = await self._fetch_atom_feed(http, ext_id) if ext_id else []
                handle = (
                    ref.identifier
                    if ref.identifier.startswith("@")
                    else f"@{re.sub(r'[^a-zA-Z0-9._-]', '', name.lower()) or 'channel'}"
                )
                return YouTubeChannelData(
                    external_channel_id=ext_id,
                    name=name,
                    handle=handle,
                    url=ref.canonical_url,
                    subscribers=subscribers,
                    recent_videos=recent_videos,
                    inferred_niche=_infer_niche(recent_videos, name),
                    source="youtube_public_feed",
                    retrieved_at=now,
                )
        except NotFoundError:
            raise
        except httpx.HTTPError as exc:
            logger.info("Public YouTube lookup unavailable (%s); using local profile", exc)

        return self._build_offline_channel(ref, language, now)

    async def _fetch_atom_feed(
        self, http: httpx.AsyncClient, channel_id: str
    ) -> list[YouTubeVideoData]:
        try:
            resp = await http.get(
                f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
            )
            if resp.status_code >= 400:
                return []
            root = ET.fromstring(resp.text)
        except (httpx.HTTPError, ET.ParseError):
            return []

        videos: list[YouTubeVideoData] = []
        for entry in root.findall("atom:entry", _ATOM_NS)[:15]:
            vid_el = entry.find("yt:videoId", _ATOM_NS)
            title_el = entry.find("atom:title", _ATOM_NS)
            pub_el = entry.find("atom:published", _ATOM_NS)
            views_el = entry.find(".//media:statistics", _ATOM_NS)
            desc_el = entry.find(".//media:description", _ATOM_NS)
            if vid_el is None or not vid_el.text:
                continue
            vid = vid_el.text.strip()
            pub_str = pub_el.text.strip() if pub_el is not None and pub_el.text else ""
            pub_dt = (
                datetime.fromisoformat(pub_str.replace("Z", "+00:00")).astimezone(UTC)
                if pub_str
                else datetime.now(UTC)
            )
            views = int(views_el.attrib.get("views", "0")) if views_el is not None else 0
            videos.append(
                YouTubeVideoData(
                    video_id=vid,
                    title=(title_el.text or "Untitled video").strip()
                    if title_el is not None
                    else "Untitled video",
                    url=f"https://www.youtube.com/watch?v={vid}",
                    published_at=pub_dt,
                    view_count=views,
                    like_count=0,
                    comment_count=0,
                    duration_seconds=480,
                    tags=[],
                    description=(desc_el.text or "")[:300] if desc_el is not None else "",
                )
            )
        return videos

    async def search_niche_videos(
        self,
        query: str,
        *,
        max_results: int = 8,
        client: httpx.AsyncClient | None = None,
    ) -> list[YouTubeVideoData]:
        """Search public YouTube videos for niche competition signals."""
        cache_key = f"yt:search:{hashlib.sha256(query.lower().encode()).hexdigest()[:16]}"
        cached = self._cache.get_json(cache_key)
        if isinstance(cached, list):
            return [YouTubeVideoData.from_dict(item) for item in cached]

        if not self._settings.youtube_api_key:
            return []
        if not self._cache.consume_quota("youtube", 101):
            return []

        owns_client = client is None
        http = client or httpx.AsyncClient(timeout=8.0)
        try:
            resp = await http.get(
                f"{self._API_BASE}/search",
                params={
                    "part": "snippet",
                    "q": query,
                    "type": "video",
                    "maxResults": str(max_results),
                    "key": self._settings.youtube_api_key,
                },
            )
            if resp.status_code >= 400:
                return []
            video_ids = [
                str(item["id"]["videoId"])
                for item in resp.json().get("items") or []
                if item.get("id", {}).get("videoId")
            ]
            if not video_ids:
                return []

            vid_resp = await http.get(
                f"{self._API_BASE}/videos",
                params={
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(video_ids),
                    "key": self._settings.youtube_api_key,
                },
            )
            if vid_resp.status_code >= 400:
                return []
            videos: list[YouTubeVideoData] = []
            for v in vid_resp.json().get("items") or []:
                snip = v.get("snippet") or {}
                vstats = v.get("statistics") or {}
                cd = v.get("contentDetails") or {}
                pub_raw = str(snip.get("publishedAt") or datetime.now(UTC).isoformat())
                pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00")).astimezone(UTC)
                vid = str(v["id"])
                videos.append(
                    YouTubeVideoData(
                        video_id=vid,
                        title=str(snip.get("title") or "Untitled video"),
                        url=f"https://www.youtube.com/watch?v={vid}",
                        published_at=pub_dt,
                        view_count=int(vstats.get("viewCount") or 0),
                        like_count=int(vstats.get("likeCount") or 0),
                        comment_count=int(vstats.get("commentCount") or 0),
                        duration_seconds=parse_iso_duration(str(cd.get("duration") or "")),
                        tags=[str(t) for t in (snip.get("tags") or [])[:10]],
                        description=str(snip.get("description") or "")[:300],
                    )
                )
            self._cache.set_json(cache_key, [v.to_dict() for v in videos], ttl_seconds=3600)
            return videos
        except httpx.HTTPError:
            return []
        finally:
            if owns_client:
                await http.aclose()

    def _build_offline_channel(
        self,
        ref: ParsedChannelRef,
        language: str,
        now: datetime,
    ) -> YouTubeChannelData:
        clean_name = ref.identifier.lstrip("@").replace("-", " ").replace("_", " ").strip()
        display_name = clean_name.title() if clean_name else "Creator Channel"
        handle = (
            ref.identifier
            if ref.identifier.startswith("@")
            else f"@{re.sub(r'[^a-zA-Z0-9._-]', '', ref.identifier) or 'channel'}"
        )
        seed = int(hashlib.sha256(handle.lower().encode()).hexdigest()[:8], 16)
        subscribers = 12_000 + (seed % 75_000)
        base_views = max(1_800, int(subscribers * 0.18))
        niche = (
            "Indian history"
            if language in {"Hindi", "Hinglish"} and "history" in handle.lower()
            else _infer_niche([], display_name)
        )
        recent_videos = [
            YouTubeVideoData(
                video_id=f"offline-{seed % 10000}-{idx}",
                title=f"{display_name}: Deep Dive #{idx + 1}",
                url=f"{ref.canonical_url}",
                published_at=now - timedelta(days=idx * 9 + 3),
                view_count=int(base_views * (2.8 if idx == 1 else (0.85 + (idx % 3) * 0.2))),
                like_count=int(base_views * 0.06),
                comment_count=int(base_views * 0.008),
                duration_seconds=540 + idx * 45,
                tags=[niche.lower(), language.lower()],
                description=f"Recent upload for {display_name}",
            )
            for idx in range(6)
        ]
        return YouTubeChannelData(
            external_channel_id=None,
            name=display_name,
            handle=handle,
            url=ref.canonical_url,
            subscribers=subscribers,
            recent_videos=recent_videos,
            inferred_niche=niche,
            source="local_fallback",
            retrieved_at=now,
        )

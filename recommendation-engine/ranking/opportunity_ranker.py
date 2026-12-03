"""Rank the idea feed and pick today's ideas.

* :func:`rank_feed_items` — news, blog and RSS items ranked by **relevance**
  to the creator's niche and region and by **urgency** (freshness), each with
  a suggested video angle and a link to the source (Creator Assistant "Idea
  feed").
* :func:`daily_ideas` — merges ranked topics from Creator Radar with urgent
  feed items into the 3-5 "ideas to make today" for the daily dashboard.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from intelligence.module_07_creator_radar.topic_ranker import RankedTopic
from ml_engine.features.training_feature_builder import content_words, jaccard

URGENCY_HALF_LIFE_H = 24.0
BREAKING_H = 6.0


@dataclass
class FeedItem:
    title: str
    url: str
    source: str
    published_at: str | None
    relevance: float
    urgency: float
    score: int
    angle: str
    matched_terms: list[str] = field(default_factory=list)
    breaking: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _age_hours(published_at: Any, now: datetime) -> float | None:
    if not published_at:
        return None
    try:
        ts = datetime.fromisoformat(str(published_at).replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return max(0.0, (now - ts).total_seconds() / 3600)


def suggest_angle(title: str, niche: str, *, breaking: bool) -> str:
    headline = title.strip().rstrip(".")
    if breaking:
        return f'Fast explainer: what "{headline}" means for {niche} viewers, and what happens next'
    if headline.endswith("?"):
        return f'Answer the question "{headline}" with evidence your audience can check'
    return f'Context video: the story behind "{headline}" and why it matters for {niche}'


def rank_feed_items(
    items: Iterable[Mapping[str, Any]],
    *,
    niche: str,
    interests: Sequence[str] = (),
    region_terms: Sequence[str] = (),
    now: datetime | None = None,
    k: int | None = None,
) -> list[FeedItem]:
    now = now or datetime.now(UTC)
    vocab = content_words(" ".join([niche, *interests]))
    region = {t.lower() for t in region_terms}
    ranked: list[FeedItem] = []
    for item in items:
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        words = content_words(f"{title} {item.get('summary', '')}")
        matched = sorted(words & vocab)
        relevance = min(1.0, len(matched) / max(1, min(3, len(vocab))))
        if region and (words & region):
            relevance = min(1.0, relevance + 0.25)
            matched += sorted(words & region)
        age = _age_hours(item.get("published_at"), now)
        urgency = 0.3 if age is None else math.exp(-math.log(2) * age / URGENCY_HALF_LIFE_H)
        breaking = age is not None and age <= BREAKING_H
        # Relevance gates the score: a fresh but off-niche headline is not an idea.
        score = int(round(100 * relevance * (0.6 + 0.4 * urgency)))
        ranked.append(
            FeedItem(
                title=title,
                url=str(item.get("url") or ""),
                source=str(item.get("source") or "News feed"),
                published_at=str(item.get("published_at")) if item.get("published_at") else None,
                relevance=round(relevance, 3),
                urgency=round(urgency, 3),
                score=score,
                angle=suggest_angle(title, niche, breaking=breaking),
                matched_terms=matched,
                breaking=breaking,
            )
        )
    ranked.sort(key=lambda f: (-f.score, -f.urgency))
    return ranked[:k] if k else ranked


@dataclass
class DailyIdea:
    title: str
    kind: str  # "topic" | "news"
    score: int
    reasons: list[str]
    source_url: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def daily_ideas(
    topics: Sequence[RankedTopic],
    feed: Sequence[FeedItem],
    *,
    k: int = 5,
    min_feed_relevance: float = 0.34,
) -> list[DailyIdea]:
    """3-5 ideas for today; at most two news items so evergreen demand is not crowded out."""
    pool: list[DailyIdea] = [
        DailyIdea(
            t.topic,
            "topic",
            t.score,
            t.reasons[:3],
            (t.sources[0].get("url") if t.sources else None),
        )
        for t in topics
    ]
    news = [f for f in feed if f.relevance >= min_feed_relevance][:2]
    pool += [
        DailyIdea(
            f.angle,
            "news",
            f.score,
            [
                f"{'Breaking' if f.breaking else 'Recent'} via {f.source}",
                f"Matches: {', '.join(f.matched_terms[:3])}",
            ],
            f.url or None,
        )
        for f in news
    ]
    pool.sort(key=lambda d: d.score, reverse=True)
    out: list[DailyIdea] = []
    for idea in pool:
        if any(jaccard(content_words(idea.title), content_words(o.title)) >= 0.5 for o in out):
            continue
        out.append(idea)
        if len(out) >= k:
            break
    return out

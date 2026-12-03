"""Demand-vs-competition scoring for a candidate topic.

Implements "score and rank ideas" from the research doc:

* **Demand** — :class:`ml_engine.models.demand_model.DemandModel` over Trends
  interest and slope, autocomplete presence, small-channel breakouts, comment
  questions and news freshness.
* **Supply / competition** — how many videos exist and how recent they are,
  whether the top results are old or poorly matched ("gap" signals), and
  whether small channels are breaking out (room to compete).

Every score carries the plain-language reasons the UI shows ("searches rising,
only 3 videos in the past year, similar channels got 5x their average views").
Search volume is not observable, so scores are directional.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from ml_engine.features.training_feature_builder import content_words
from ml_engine.inference.predict import Predictor, get_predictor
from ml_engine.models import Prediction

SMALL_CHANNEL_SUBSCRIBERS = 100_000


@dataclass
class TopicSignals:
    """Everything known about one candidate topic. ``None`` means not measured."""

    topic: str
    trend_interest: float | None = None  # Google Trends 0-100 (0-1 is rescaled)
    trend_slope: float | None = None  # relative change, e.g. +0.3 = rising 30 %
    autocomplete_hits: int | None = None
    comment_questions: int | None = None
    news_age_hours: float | None = None
    competing_videos: list[Mapping[str, Any]] = field(default_factory=list)
    sources: list[Mapping[str, str]] = field(default_factory=list)
    signal_kind: str = "trend"  # trend | news | evergreen | comment


@dataclass
class CompetitionAnalysis:
    measured: bool
    n_videos: int = 0
    n_recent: int = 0  # published in the last 365 days
    median_age_days: float | None = None
    mismatch_share: float | None = None
    small_channel_breakout: float | None = None  # best views / subscribers ratio
    competition: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OpportunityScore:
    topic: str
    demand: Prediction
    competition: CompetitionAnalysis
    opportunity: float
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "demand": self.demand.to_dict(),
            "competition": self.competition.to_dict(),
            "opportunity": round(self.opportunity, 4),
            "reasons": self.reasons,
            "label": "directional estimate",
        }


def _parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, v))


def analyse_competition(
    topic: str, videos: Sequence[Mapping[str, Any]], *, now: datetime | None = None
) -> CompetitionAnalysis:
    if not videos:
        return CompetitionAnalysis(measured=False)
    now = now or datetime.now(UTC)
    terms = content_words(topic)
    ages: list[float] = []
    ratios: list[float] = []
    mismatched = 0
    for v in videos:
        ts = _parse_ts(v.get("published_at"))
        if ts:
            ages.append(max(0.0, (now - ts).total_seconds() / 86400))
        subs = v.get("channel_subscribers") or v.get("subscribers")
        views = v.get("views") or v.get("view_count")
        if subs and views and 0 < float(subs) < SMALL_CHANNEL_SUBSCRIBERS:
            ratios.append(float(views) / float(subs))
        if terms and not (content_words(str(v.get("title", ""))) & terms):
            mismatched += 1

    n = len(videos)
    n_recent = sum(1 for a in ages if a <= 365)
    median_age = statistics.median(ages) if ages else None
    mismatch = mismatched / n if terms else None
    breakout = max(ratios) if ratios else None

    saturation = 1 - math.exp(-n_recent / 12.0) if ages else 1 - math.exp(-n / 20.0)
    staleness = _clip01(((median_age or 0) - 180) / 900) if median_age is not None else 0.0
    breakout_room = _clip01(((breakout or 0) - 1.0) / 4.0)
    competition = _clip01(
        0.6 * saturation
        + 0.25 * (1 - staleness)
        + 0.15 * (1 - (mismatch or 0.0))
        - 0.15 * breakout_room
    )
    return CompetitionAnalysis(True, n, n_recent, median_age, mismatch, breakout, competition)


def _reasons(s: TopicSignals, demand: Prediction, comp: CompetitionAnalysis) -> list[str]:
    out: list[str] = []
    if s.signal_kind == "news" and s.news_age_hours is not None and s.news_age_hours <= 48:
        out.append(f"Breaking: in the news {int(s.news_age_hours)}h ago")
    if s.trend_slope is not None and s.trend_slope >= 0.1:
        out.append(f"Searches rising (+{s.trend_slope * 100:.0f}% on Google Trends)")
    elif s.trend_slope is not None and s.trend_slope <= -0.1:
        out.append(f"Searches cooling ({s.trend_slope * 100:.0f}% on Google Trends)")
    if s.autocomplete_hits:
        out.append(f"Appears in {s.autocomplete_hits} YouTube search suggestion(s)")
    if s.comment_questions:
        out.append(f"{s.comment_questions} viewer question(s) about it in comments")
    if comp.measured:
        if comp.n_recent == 0:
            out.append("No videos on it in the past year")
        elif comp.n_recent <= 5:
            out.append(
                f"Only {comp.n_recent} video{'' if comp.n_recent == 1 else 's'} "
                "on it in the past year"
            )
        else:
            out.append(f"{comp.n_recent} videos on it in the past year")
        if comp.median_age_days is not None and comp.median_age_days > 730:
            out.append(f"Top results are about {comp.median_age_days / 365:.0f} years old")
        if comp.mismatch_share is not None and comp.mismatch_share >= 0.5:
            out.append("Most top results don't match the search well")
        if comp.small_channel_breakout is not None and comp.small_channel_breakout >= 2:
            out.append(
                f"Small channels got {comp.small_channel_breakout:.0f}x "
                "their subscriber count in views"
            )
    else:
        out.append("Competition not measured yet")
    if not out:
        out.extend(demand.reasons[:2])
    return out


def score_opportunity(
    signals: TopicSignals, *, now: datetime | None = None, predictor: Predictor | None = None
) -> OpportunityScore:
    comp = analyse_competition(signals.topic, signals.competing_videos, now=now)
    interest = signals.trend_interest
    if interest is not None and interest <= 1.0:
        interest *= 100.0
    demand = (predictor or get_predictor()).predict(
        "demand_model",
        {
            "trend_interest": interest,
            "trend_slope": signals.trend_slope,
            "autocomplete_hits": signals.autocomplete_hits,
            "small_channel_view_ratio": comp.small_channel_breakout,
            "comment_questions": signals.comment_questions,
            "news_age_hours": signals.news_age_hours,
        },
    )
    # Competition discounts demand but never erases it: a crowded topic with
    # huge demand can still be worth making with a differentiated angle.
    opportunity = demand.value * (1 - 0.7 * comp.competition)
    return OpportunityScore(
        signals.topic, demand, comp, _clip01(opportunity), _reasons(signals, demand, comp)
    )

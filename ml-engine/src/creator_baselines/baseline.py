"""Per-creator performance baselines.

Every "is this good?" question in CreatorPilot is answered relative to the
creator's own history ("similar channels got 5x their average views"), so the
baseline uses robust statistics (median and quartiles) that one viral outlier
cannot drag around, and shrinks toward a niche prior when history is short.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _quantile(values: Sequence[float], q: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


@dataclass(frozen=True)
class CreatorBaseline:
    creator_id: str
    n_videos: int
    median_views: float
    p25_views: float
    p75_views: float
    median_avg_view_pct: float | None
    median_ctr: float | None
    median_duration_s: float | None
    upload_interval_days: float | None
    shrinkage: float  # 0 = pure niche prior, 1 = pure creator history

    def view_multiple(self, views: float) -> float:
        """How many times the creator's typical video this result is."""
        return float(views) / self.median_views if self.median_views > 0 else 0.0

    def log2_ratio(self, views: float) -> float:
        return math.log2(max(1.0, float(views)) / max(1.0, self.median_views))

    def percentile_band(self, views: float) -> str:
        if views >= self.p75_views:
            return "above typical"
        if views <= self.p25_views:
            return "below typical"
        return "typical"

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def compute_baseline(
    creator_id: str,
    history: Sequence[Mapping[str, Any]],
    *,
    niche_prior_views: float | None = None,
    prior_strength: int = 8,
    recent: int | None = 30,
) -> CreatorBaseline:
    """Build a baseline from a creator's past videos.

    ``history`` items may carry ``views``, ``avg_view_pct``, ``ctr``,
    ``duration_s`` and ``published_at`` (ISO-8601). Only the ``recent`` most
    recent videos are used so a channel's current audience size dominates.
    The median is blended with ``niche_prior_views`` on the log scale with
    weight ``n / (n + prior_strength)``.
    """
    items = [h for h in history if h.get("views") is not None]
    items.sort(key=lambda h: str(h.get("published_at", "")))
    if recent:
        items = items[-recent:]
    views = [max(0.0, float(h["views"])) for h in items]
    n = len(views)

    med = statistics.median(views) if views else 0.0
    weight = n / (n + prior_strength) if niche_prior_views else 1.0
    if niche_prior_views and niche_prior_views > 0:
        log_med = math.log(max(1.0, med)) if n else math.log(niche_prior_views)
        med = math.exp(weight * log_med + (1 - weight) * math.log(niche_prior_views))

    def med_of(key: str) -> float | None:
        vals = [float(h[key]) for h in items if h.get(key) is not None]
        return statistics.median(vals) if vals else None

    interval = None
    dates = [str(h["published_at"]) for h in items if h.get("published_at")]
    if len(dates) >= 2:
        from datetime import datetime

        ts = sorted(datetime.fromisoformat(d.replace("Z", "+00:00")) for d in dates)
        gaps = [(b - a).total_seconds() / 86400 for a, b in zip(ts, ts[1:], strict=False)]
        interval = statistics.median(gaps)

    return CreatorBaseline(
        creator_id=creator_id,
        n_videos=n,
        median_views=med,
        p25_views=_quantile(views, 0.25) if views else med * 0.6,
        p75_views=_quantile(views, 0.75) if views else med * 1.6,
        median_avg_view_pct=med_of("avg_view_pct"),
        median_ctr=med_of("ctr"),
        median_duration_s=med_of("duration_s"),
        upload_interval_days=interval,
        shrinkage=round(weight, 3),
    )

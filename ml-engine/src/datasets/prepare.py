"""Turn raw collected rows into :class:`VideoRecord`s with creator-relative targets.

Raw rows have the shape the M3 tracking payload writes and ``collect_records``
reads::

    {"creator_id": "c1", "video_id": "v1",
     "published_at": "2025-01-01T00:00:00Z",
     "features": {"resolution_height": 1080},
     "outcomes": {"views": 1200, "avg_view_pct": 0.42},
     "niche": "tech"}

Targets that need a creator history — ``log2_view_ratio`` and
``beat_baseline`` — use only videos published *before* the current one, so a
row never sees its own outcome or a later one.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from statistics import median
from typing import Any

#: Outcome columns that are already a target for one of the six models.
PASSTHROUGH_TARGETS = ("avg_view_pct", "clip_engagement", "window_exit_rate")

#: Default number of earlier videos needed before a ratio target is measurable.
DEFAULT_MIN_HISTORY = 3


@dataclass
class VideoRecord:
    """One video, its pre-publish features and the targets derived from outcomes."""

    creator_id: str
    video_id: str
    published_at: datetime
    features: dict[str, float] = field(default_factory=dict)
    targets: dict[str, float] = field(default_factory=dict)
    niche: str = ""

    def row(self) -> dict[str, float]:
        """Feature row handed to the models (never includes outcomes)."""
        return dict(self.features)

    def to_dict(self) -> dict[str, Any]:
        return {
            "creator_id": self.creator_id,
            "video_id": self.video_id,
            "published_at": self.published_at.isoformat(),
            "features": dict(self.features),
            "targets": dict(self.targets),
            "niche": self.niche,
        }


def parse_timestamp(value: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp that must carry a UTC offset."""
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            raise ValueError("published_at is empty")
        # `fromisoformat` accepts a trailing Z only from Python 3.11, but be explicit.
        if text.endswith(("Z", "z")):
            text = f"{text[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"published_at is not ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"published_at needs a UTC offset: {value!r}")
    return parsed.astimezone(UTC)


def _number(value: Any) -> float | None:
    """Return a finite float for numeric input, else ``None`` (never guesses)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _features(raw: Any) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for name, value in raw.items():
        number = _number(value)
        if number is not None:
            out[str(name)] = number
    return out


def prepare_records(
    raw: Sequence[Mapping[str, Any]],
    min_history: int = DEFAULT_MIN_HISTORY,
) -> list[VideoRecord]:
    """Build sorted records, deriving targets from the creator's earlier videos.

    ``min_history`` is how many earlier videos a creator must have before a
    ``log2_view_ratio`` target is measurable; rows below that threshold are
    kept with only their pass-through targets (they still train other models
    and can still be scored).
    """
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in raw:
        if not isinstance(row, Mapping):
            continue
        grouped.setdefault(str(row.get("creator_id", "")).strip(), []).append(row)

    records: list[VideoRecord] = []
    for creator_id, rows in grouped.items():
        parsed = sorted(
            ((parse_timestamp(row["published_at"]), row) for row in rows),
            key=lambda pair: pair[0],
        )
        history: list[float] = []
        for published_at, row in parsed:
            outcomes = row.get("outcomes")
            outcomes = outcomes if isinstance(outcomes, Mapping) else {}
            record = VideoRecord(
                creator_id=creator_id,
                video_id=str(row.get("video_id", "")).strip(),
                published_at=published_at,
                features=_features(row.get("features")),
                niche=str(row.get("niche", "") or ""),
            )

            views = _number(outcomes.get("views"))
            if views is not None and len(history) >= max(min_history, 0) and history:
                baseline = median(history[-min_history:] if min_history > 0 else history)
                if baseline > 0:
                    ratio = math.log2(views / baseline)
                    record.targets["log2_view_ratio"] = ratio
                    record.targets["beat_baseline"] = 1.0 if ratio > 0 else 0.0

            for name in PASSTHROUGH_TARGETS:
                value = _number(outcomes.get(name))
                if value is not None:
                    record.targets[name] = value

            records.append(record)
            if views is not None:
                history.append(views)

    records.sort(key=lambda r: (r.published_at, r.creator_id, r.video_id))
    return records

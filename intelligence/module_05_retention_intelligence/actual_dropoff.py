"""Find real drop-off points in an Analytics retention curve.

Input points are ``(x, retention)`` where ``x`` is either seconds or the
elapsed-video ratio YouTube Analytics reports (0-1, ``elapsedVideoTimeRatio``)
and retention is the share of the audience still watching
(``audienceWatchRatio``). A drop is "steep" when it is far above the curve's
typical per-step decline (median + k * MAD).
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from intelligence.module_05_retention_intelligence.retention_explanations import explain

Point = tuple[float, float]


@dataclass
class DropEvent:
    start_s: float
    end_s: float
    drop: float  # absolute share of audience lost in this step
    severity: str  # "high" | "medium"
    reason: str = ""
    fix: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def to_seconds(points: Sequence[Sequence[float]], duration_s: float) -> list[Point]:
    """Normalise to (seconds, retention), sorted, accepting ratio-based x values."""
    pts = sorted((float(x), float(r)) for x, r in points)
    if pts and pts[-1][0] <= 1.0 + 1e-9 and duration_s > 1.0:
        pts = [(x * duration_s, r) for x, r in pts]
    return pts


def resample(points: Sequence[Point], step_s: float, duration_s: float) -> list[Point]:
    if not points:
        return []
    out: list[Point] = []
    t = 0.0
    j = 0
    while t <= duration_s + 1e-9:
        while j + 1 < len(points) and points[j + 1][0] < t:
            j += 1
        if t <= points[0][0]:
            r = points[0][1]
        elif j + 1 >= len(points):
            r = points[-1][1]
        else:
            (t0, r0), (t1, r1) = points[j], points[j + 1]
            r = r0 if t1 == t0 else r0 + (r1 - r0) * (t - t0) / (t1 - t0)
        out.append((t, r))
        t += step_s
    return out


def average_view_fraction(points: Sequence[Point], duration_s: float) -> float:
    if len(points) < 2 or duration_s <= 0:
        return 0.0
    area = sum(
        (t1 - t0) * (r0 + r1) / 2 for (t0, r0), (t1, r1) in zip(points, points[1:], strict=False)
    )
    return min(1.0, area / duration_s)


def find_drops(
    points: Sequence[Sequence[float]],
    duration_s: float,
    *,
    step_s: float | None = None,
    k: float = 2.5,
    min_drop: float = 0.02,
    skip_first_s: float = 0.0,
) -> list[DropEvent]:
    step = step_s or max(2.0, duration_s / 50.0)
    grid = resample(to_seconds(points, duration_s), step, duration_s)
    steps = [(t0, t1, r0 - r1) for (t0, r0), (t1, r1) in zip(grid, grid[1:], strict=False)]
    body = [d for t0, _, d in steps if t0 >= max(skip_first_s, 30.0)] or [d for _, _, d in steps]
    if not body:
        return []
    med = statistics.median(body)
    mad = statistics.median([abs(d - med) for d in body]) or 1e-3
    threshold = med + k * mad
    events: list[DropEvent] = []
    for t0, t1, d in steps:
        if t0 < skip_first_s or d < max(min_drop, threshold):
            continue
        sev = "high" if d >= med + 2 * k * mad else "medium"
        if events and abs(events[-1].end_s - t0) < 1e-6:
            events[-1].end_s, events[-1].drop = t1, events[-1].drop + d
            continue
        events.append(DropEvent(t0, t1, d, sev))
    for e in events:
        text = explain("steep_drop", e.start_s, e.end_s, drop=e.drop)
        e.reason, e.fix = text.reason, text.fix
    return events

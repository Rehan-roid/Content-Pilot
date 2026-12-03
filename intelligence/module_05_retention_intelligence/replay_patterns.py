"""Detect re-watch spikes in an actual retention curve.

When the curve *rises*, viewers scrubbed back to watch a moment again. These
are the strongest stretches of the video and the best clip candidates for
repurposing (the research doc links the retention map to that feature).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from intelligence.module_05_retention_intelligence.actual_dropoff import resample, to_seconds
from intelligence.module_05_retention_intelligence.retention_explanations import explain


@dataclass
class ReplaySpike:
    start_s: float
    end_s: float
    gain: float
    reason: str = ""
    fix: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_replays(
    points: Sequence[Sequence[float]],
    duration_s: float,
    *,
    step_s: float | None = None,
    min_gain: float = 0.01,
) -> list[ReplaySpike]:
    step = step_s or max(2.0, duration_s / 50.0)
    grid = resample(to_seconds(points, duration_s), step, duration_s)
    spikes: list[ReplaySpike] = []
    for (t0, r0), (t1, r1) in zip(grid, grid[1:], strict=False):
        gain = r1 - r0
        if gain < min_gain:
            continue
        if spikes and abs(spikes[-1].end_s - t0) < 1e-6:
            spikes[-1].end_s, spikes[-1].gain = t1, spikes[-1].gain + gain
            continue
        spikes.append(ReplaySpike(t0, t1, gain))
    for s in spikes:
        text = explain("replay", s.start_s, s.end_s)
        s.reason, s.fix = text.reason, text.fix
    spikes.sort(key=lambda s: s.gain, reverse=True)
    return spikes

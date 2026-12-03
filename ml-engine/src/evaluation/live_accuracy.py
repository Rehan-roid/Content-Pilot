"""Track how predictions hold up once real outcomes arrive.

Backs the frontend "prediction accuracy" panel and the M3 outcome-tracking
job: every stored prediction is later paired with the observed value, and
this module summarises error, interval coverage, directional hit-rate and
drift (recent error much worse than historic error).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ml_engine.evaluation import metrics


@dataclass(frozen=True)
class Observation:
    prediction_id: str
    model_id: str
    predicted: float
    actual: float
    observed_at: datetime
    lower: float | None = None
    upper: float | None = None


def summarise(
    observations: Iterable[Observation],
    *,
    pivot: float = 0.0,
    recent: int = 20,
    drift_ratio: float = 1.5,
) -> dict[str, dict[str, Any]]:
    """Per-model accuracy summary. ``pivot`` defines "direction" (0 = baseline for log ratios)."""
    grouped: dict[str, list[Observation]] = defaultdict(list)
    for obs in observations:
        grouped[obs.model_id].append(obs)

    out: dict[str, dict[str, Any]] = {}
    for model_id, items in grouped.items():
        items.sort(key=lambda o: o.observed_at)
        y = [o.actual for o in items]
        p = [o.predicted for o in items]
        summary: dict[str, Any] = {
            "n": len(items),
            "mae": round(metrics.mae(y, p), 4),
            "directional_accuracy": round(metrics.directional_accuracy(y, p, pivot), 4),
        }
        banded = [o for o in items if o.lower is not None and o.upper is not None]
        if banded:
            summary["interval_coverage"] = round(
                metrics.interval_coverage(
                    [o.actual for o in banded],
                    [float(o.lower) for o in banded],  # type: ignore[arg-type]
                    [float(o.upper) for o in banded],  # type: ignore[arg-type]
                ),
                4,
            )
        drift = False
        if len(items) >= 2 * recent:
            old = items[:-recent]
            new = items[-recent:]
            old_mae = metrics.mae([o.actual for o in old], [o.predicted for o in old])
            new_mae = metrics.mae([o.actual for o in new], [o.predicted for o in new])
            summary["recent_mae"] = round(new_mae, 4)
            drift = old_mae > 0 and new_mae / old_mae >= drift_ratio
        summary["drift_detected"] = drift
        out[model_id] = summary
    return out

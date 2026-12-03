"""Compare the predicted retention curve with the real one once Analytics connects.

Produces the numbers behind the "prediction accuracy" panel and an
:class:`~ml_engine.evaluation.live_accuracy.Observation` so M3's outcome
tracking can feed live accuracy monitoring and future retraining.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from intelligence.module_05_retention_intelligence.actual_dropoff import (
    DropEvent,
    average_view_fraction,
    resample,
    to_seconds,
)
from intelligence.module_05_retention_intelligence.predicted_risk import RiskSegment
from ml_engine.evaluation import metrics
from ml_engine.evaluation.live_accuracy import Observation
from ml_engine.models.retention_model import RetentionCurve


@dataclass
class ComparisonReport:
    curve_mae: float
    curve_correlation: float
    predicted_avg_view_fraction: float
    actual_avg_view_fraction: float
    drop_recall: float | None  # share of real drops we flagged as medium/high risk
    drop_precision: float | None  # share of flagged segments that really dropped
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _overlaps(a0: float, a1: float, b0: float, b1: float, slack: float = 5.0) -> bool:
    return a0 <= b1 + slack and b0 <= a1 + slack


def compare(
    predicted: RetentionCurve,
    segments: Sequence[RiskSegment],
    actual_points: Sequence[Sequence[float]],
    actual_drops: Sequence[DropEvent],
    duration_s: float,
) -> ComparisonReport:
    step = max(2.0, duration_s / 50.0)
    actual = resample(to_seconds(actual_points, duration_s), step, duration_s)
    ts = [t for t, _ in actual]
    y_act = [r for _, r in actual]
    y_pred = [predicted.retention_at(t) for t in ts]
    mae = metrics.mae(y_act, y_pred)
    corr = metrics.pearson(y_act, y_pred) if len(ts) > 2 else 0.0

    flagged = [s for s in segments if s.risk in ("high", "medium")]
    recall = (
        sum(
            any(_overlaps(d.start_s, d.end_s, s.start_s, s.end_s) for s in flagged)
            for d in actual_drops
        )
        / len(actual_drops)
        if actual_drops
        else None
    )
    precision = (
        sum(
            any(_overlaps(s.start_s, s.end_s, d.start_s, d.end_s) for d in actual_drops)
            for s in flagged
        )
        / len(flagged)
        if flagged and actual_drops
        else None
    )
    verdict = "close" if mae <= 0.06 else "roughly right" if mae <= 0.12 else "off"
    return ComparisonReport(
        curve_mae=round(mae, 4),
        curve_correlation=round(corr, 4),
        predicted_avg_view_fraction=round(predicted.avg_view_fraction, 4),
        actual_avg_view_fraction=round(average_view_fraction(actual, duration_s), 4),
        drop_recall=None if recall is None else round(recall, 3),
        drop_precision=None if precision is None else round(precision, 3),
        verdict=verdict,
    )


def to_observation(
    report: ComparisonReport, *, prediction_id: str, observed_at: datetime | None = None
) -> Observation:
    return Observation(
        prediction_id=prediction_id,
        model_id="retention_model",
        predicted=report.predicted_avg_view_fraction,
        actual=report.actual_avg_view_fraction,
        observed_at=observed_at or datetime.now(UTC),
    )

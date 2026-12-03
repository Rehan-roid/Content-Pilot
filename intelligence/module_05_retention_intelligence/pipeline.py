"""Module 05 — Retention intelligence pipeline.

One entry point, :func:`analyse_retention`, for both inputs the product
accepts:

* a video (backend ``VideoFeatureSummary`` or M1 feature bundle), and
* a script, for the cheaper pre-production "early check".

Output is labelled ``predicted`` until a real Analytics retention curve is
passed in; then real drops, re-watch spikes and a predicted-vs-actual
comparison are added and the timeline is labelled ``actual``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from intelligence.module_05_retention_intelligence.actual_dropoff import (
    DropEvent,
    find_drops,
)
from intelligence.module_05_retention_intelligence.payoff_check import PayoffReport, check_payoff
from intelligence.module_05_retention_intelligence.predicted_risk import RiskSegment, predict_risk
from intelligence.module_05_retention_intelligence.predicted_vs_actual import (
    ComparisonReport,
    compare,
)
from intelligence.module_05_retention_intelligence.replay_patterns import ReplaySpike, find_replays
from intelligence.module_05_retention_intelligence.retention_explanations import explain
from intelligence.module_05_retention_intelligence.weak_segment_detection import (
    WeakSegment,
    detect_weak_segments,
)
from ml_engine.features.training_feature_builder import (
    bundle_to_summary,
    retention_windows,
    script_windows,
)
from ml_engine.features.training_feature_builder import (
    field as get,
)
from ml_engine.inference.predict import Predictor
from ml_engine.models.retention_model import RetentionCurve

MODULE_ID = "module_05_retention_intelligence"
MODULE_VERSION = "0.1.0"


@dataclass
class RetentionReport:
    duration_s: float
    label: str  # "predicted" | "actual"
    curve: RetentionCurve
    segments: list[RiskSegment]
    weak_segments: list[WeakSegment]
    payoff: PayoffReport
    actual_drops: list[DropEvent] = field(default_factory=list)
    replays: list[ReplaySpike] = field(default_factory=list)
    comparison: ComparisonReport | None = None

    def dropoff(self) -> list[dict[str, Any]]:
        """Timeline for the UI: predicted segments, overridden by real drops when known."""
        items = [s.to_dropoff() for s in self.segments]
        for d in self.actual_drops:
            items.append(
                {
                    "start_s": round(d.start_s, 1),
                    "end_s": round(d.end_s, 1),
                    "risk": d.severity,
                    "reason": d.reason,
                    "fix": d.fix,
                }
            )
        return sorted(items, key=lambda i: i["start_s"])

    def risk_points(self) -> list[dict[str, Any]]:
        """Every concrete, timestamped issue (weak segments + payoff), most severe first."""
        points = [
            {
                "kind": w.kind,
                "start_s": w.start_s,
                "end_s": w.end_s,
                "severity": w.severity,
                "reason": w.reason,
                "fix": w.fix,
            }
            for w in self.weak_segments
        ]
        if self.payoff.status in ("late", "missing"):
            at = self.payoff.payoff_at_s or self.duration_s * 0.5
            e = explain(f"payoff_{self.payoff.status}", at, at)
            points.append(
                {
                    "kind": f"payoff_{self.payoff.status}",
                    "start_s": at,
                    "end_s": at,
                    "severity": 0.7 if self.payoff.status == "missing" else 0.5,
                    "reason": e.reason,
                    "fix": e.fix,
                }
            )
        if not self.payoff.ending_has_takeaway and self.payoff.status != "unknown":
            at = self.duration_s * 0.9
            e = explain("no_takeaway", at, self.duration_s)
            points.append(
                {
                    "kind": "no_takeaway",
                    "start_s": at,
                    "end_s": self.duration_s,
                    "severity": 0.35,
                    "reason": e.reason,
                    "fix": e.fix,
                }
            )
        return sorted(points, key=lambda p: (-p["severity"], p["start_s"]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": MODULE_ID,
            "version": MODULE_VERSION,
            "label": self.label,
            "duration_s": self.duration_s,
            "predicted_curve": self.curve.to_dict(),
            "dropoff": self.dropoff(),
            "risk_points": self.risk_points(),
            "payoff": self.payoff.to_dict(),
            "replays": [r.to_dict() for r in self.replays],
            "comparison": self.comparison.to_dict() if self.comparison else None,
        }


def analyse_retention(
    video: Any = None,
    *,
    title: str | None = None,
    script: str | None = None,
    actual_curve: Sequence[Sequence[float]] | None = None,
    predictor: Predictor | None = None,
) -> RetentionReport:
    """Analyse a video summary / M1 bundle, or a script when no video is given."""
    if video is None and not script:
        raise ValueError("pass a video summary/bundle or a script")

    if video is not None:
        summary: Any = video
        if (
            isinstance(video, Mapping)
            and "transcript_segments" in video
            and "schema_version" in video
        ):
            summary = bundle_to_summary(video)
        title = title or get(summary, "title")
        windows = retention_windows(summary, title=title)
        duration = float(get(summary, "duration_seconds", 0.0) or 0.0)
    else:
        windows, duration = script_windows(script or "", title=title)
    return analyse_windows(
        windows, duration_s=duration, title=title, actual_curve=actual_curve, predictor=predictor
    )


def analyse_windows(
    windows: Sequence[Mapping[str, Any]],
    *,
    duration_s: float,
    title: str | None = None,
    actual_curve: Sequence[Sequence[float]] | None = None,
    payoff: PayoffReport | None = None,
    predictor: Predictor | None = None,
) -> RetentionReport:
    """Run the analysis on pre-built windows (e.g. from a summary without raw text).

    ``payoff`` overrides the transcript-based payoff check when the caller
    already knows it (the backend script summary carries those flags).
    """
    duration = duration_s
    curve, segments = predict_risk(windows, predictor)
    report = RetentionReport(
        duration_s=round(duration, 2),
        label="predicted",
        curve=curve,
        segments=segments,
        weak_segments=detect_weak_segments(windows, title=title),
        payoff=payoff or check_payoff(windows, title=title, duration_s=duration),
    )
    if actual_curve:
        report.label = "actual"
        report.actual_drops = find_drops(actual_curve, duration)
        report.replays = find_replays(actual_curve, duration)
        report.comparison = compare(curve, segments, actual_curve, report.actual_drops, duration)
    return report


def windows_for(
    video: Any = None, *, title: str | None = None, script: str | None = None
) -> list[Mapping[str, Any]]:
    """Expose the windows used by the pipeline (clip scoring reuses them)."""
    if video is not None:
        return retention_windows(video, title=title)
    return script_windows(script or "", title=title)[0]

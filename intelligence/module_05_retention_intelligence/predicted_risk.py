"""Predicted drop-off risk per stretch of the video.

Runs the M2 :class:`RetentionModel` over content windows, converts hazards
to a common 10-second scale, classifies risk and merges neighbouring windows
with the same cause into segments for the drop-off timeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from intelligence.module_05_retention_intelligence.retention_explanations import explain
from ml_engine.inference.predict import Predictor, get_predictor
from ml_engine.models.retention_model import RetentionCurve, WindowRisk

#: Exit probability per 10 s that marks a window as high / medium risk.
HIGH_RISK = 0.075
MEDIUM_RISK = 0.05

_FLAG_FEATURES = (
    "is_intro",
    "static_visual",
    "silence_share",
    "off_topic",
    "low_audio_energy",
    "repetition",
    "is_outro",
)


@dataclass
class RiskSegment:
    start_s: float
    end_s: float
    risk: str  # "high" | "medium" | "low"
    kind: str
    reason: str
    fix: str | None
    hazard_per_10s: float
    predicted_retention_start: float
    predicted_retention_end: float

    def to_dropoff(self) -> dict[str, Any]:
        """Shape used by the backend/frontend drop-off timeline."""
        return {
            "start_s": round(self.start_s, 1),
            "end_s": round(self.end_s, 1),
            "risk": self.risk,
            "reason": self.reason,
            "fix": self.fix,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hazard_10s(w: WindowRisk) -> float:
    length = max(1e-9, w.end_s - w.start_s)
    return 1.0 - (1.0 - w.hazard) ** (10.0 / length)


def _main_driver(w: WindowRisk) -> str:
    flags = [(k, w.contributions.get(k, 0.0)) for k in _FLAG_FEATURES]
    best = max(flags, key=lambda kv: kv[1], default=("steady", 0.0))
    return best[0] if best[1] > 0.05 else "steady"


def classify(h10: float) -> str:
    if h10 >= HIGH_RISK:
        return "high"
    if h10 >= MEDIUM_RISK:
        return "medium"
    return "low"


def predict_risk(
    windows: Sequence[Mapping[str, Any]], predictor: Predictor | None = None
) -> tuple[RetentionCurve, list[RiskSegment]]:
    curve = (predictor or get_predictor()).predict_retention(windows)
    segments: list[RiskSegment] = []
    for w in curve.windows:
        h10 = _hazard_10s(w)
        risk = classify(h10)
        kind = _main_driver(w) if risk != "low" else "steady"
        prev = segments[-1] if segments else None
        if prev and prev.risk == risk and prev.kind == kind:
            span_old = prev.end_s - prev.start_s
            span_new = w.end_s - w.start_s
            prev.hazard_per_10s = (prev.hazard_per_10s * span_old + h10 * span_new) / (
                span_old + span_new
            )
            prev.end_s = w.end_s
            prev.predicted_retention_end = w.retention_end
            continue
        segments.append(
            RiskSegment(
                start_s=w.start_s,
                end_s=w.end_s,
                risk=risk,
                kind=kind,
                reason="",
                fix=None,
                hazard_per_10s=h10,
                predicted_retention_start=w.retention_start,
                predicted_retention_end=w.retention_end,
            )
        )
    for seg in segments:
        text = explain(seg.kind, seg.start_s, seg.end_s)
        seg.reason, seg.fix = text.reason, text.fix
    return curve, segments

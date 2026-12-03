"""Retention model: predicted drop-off hazard per time window and the implied curve.

A per-window hazard (probability a still-watching viewer leaves during that
window) is modelled with a logistic link over content signals. Chaining the
hazards gives a predicted audience-retention curve and average view
percentage. The research doc requires this to be labelled **predicted**: it is
inferred from content patterns and is replaced by real curves once Analytics
is connected (see intelligence/module_05 ``predicted_vs_actual``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ml_engine.models import FeatureSpec, Prediction, ScoringModel


class RetentionModel(ScoringModel):
    """Window-level hazard model. Positive weights *increase* the chance of leaving."""

    model_id = "retention_model"
    version = "0.1.0"
    link = "logistic"
    # Contributions are centred at each feature's midpoint, so the bias is set
    # such that an ordinary mid-video window (no flags raised, moderate cut
    # rate, no hook line) lands at ~3.5 % exit chance per 10 s, and an intro
    # window at ~10 % — in line with typical public retention curve shapes.
    bias = -0.95
    features = (
        # Flags default to "not raised" when the signal is unavailable (e.g. no
        # visuals for a script); that keeps the calibrated baseline and the
        # missing input still lowers confidence.
        FeatureSpec("is_intro", 1.1, bad="Viewers decide in the first seconds", default=0),
        FeatureSpec("is_outro", 0.9, bad="Wrap-up and sign-off invite exits", default=0),
        FeatureSpec("static_visual", 0.9, bad="No visual change in this stretch", default=0),
        FeatureSpec("low_audio_energy", 0.7, bad="Quiet or low-energy delivery", default=0),
        FeatureSpec("silence_share", 0.8, bad="Dead air", default=0),
        FeatureSpec("repetition", 0.6, bad="Repeats an earlier point", default=0),
        FeatureSpec("off_topic", 0.7, bad="Drifts from the title's promise", default=0),
        FeatureSpec(
            "scene_cut_rate", -0.6, lo=0.0, hi=0.5, good="Frequent cuts hold attention", default=0.2
        ),
        FeatureSpec("has_hook_line", -0.8, good="A hook line re-engages viewers", default=0),
    )

    def explain(self, pred: Prediction, k: int = 3) -> list[str]:
        """Reasons for a hazard model: positive contribution = higher exit risk."""
        specs = {s.name: s for s in self.features}
        reasons: list[str] = []
        for name, contrib in pred.top_drivers(k):
            spec = specs.get(name)
            if spec is None or abs(contrib) < 0.05:
                continue
            text = spec.bad if contrib > 0 else spec.good
            if text:
                reasons.append(text)
        return reasons


@dataclass
class WindowRisk:
    start_s: float
    end_s: float
    hazard: float
    retention_start: float
    retention_end: float
    reasons: list[str] = field(default_factory=list)
    contributions: dict[str, float] = field(default_factory=dict)


@dataclass
class RetentionCurve:
    """Predicted audience retention; ``points`` are (seconds, share still watching)."""

    model_id: str
    version: str
    points: list[tuple[float, float]]
    windows: list[WindowRisk]
    avg_view_fraction: float
    label: str = "predicted"

    def retention_at(self, t: float) -> float:
        """Linear interpolation of the curve at time ``t`` (seconds)."""
        if not self.points:
            return 1.0
        if t <= self.points[0][0]:
            return self.points[0][1]
        for (t0, r0), (t1, r1) in zip(self.points, self.points[1:], strict=False):
            if t0 <= t <= t1:
                return r0 if t1 == t0 else r0 + (r1 - r0) * (t - t0) / (t1 - t0)
        return self.points[-1][1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "label": self.label,
            "avg_view_fraction": round(self.avg_view_fraction, 4),
            "points": [[round(t, 2), round(r, 4)] for t, r in self.points],
            "windows": [
                {
                    "start_s": round(w.start_s, 2),
                    "end_s": round(w.end_s, 2),
                    "hazard": round(w.hazard, 4),
                    "retention_start": round(w.retention_start, 4),
                    "retention_end": round(w.retention_end, 4),
                    "reasons": w.reasons,
                }
                for w in self.windows
            ],
        }


def predict_curve(model: RetentionModel, windows: Sequence[Mapping[str, Any]]) -> RetentionCurve:
    """Chain window hazards into a retention curve.

    Each window mapping needs ``start_s`` and ``end_s`` plus any of the model's
    feature names. Hazards are rescaled by window length relative to 10 s so
    the curve does not depend on how finely the video was cut.
    """
    retention = 1.0
    points: list[tuple[float, float]] = []
    risks: list[WindowRisk] = []
    area = 0.0
    total = 0.0
    for win in windows:
        start, end = float(win["start_s"]), float(win["end_s"])
        length = end - start
        if length <= 0:
            continue
        pred = model.predict(win)
        hazard = 1.0 - (1.0 - pred.value) ** (length / 10.0)
        if not points:
            points.append((start, retention))
        r_end = retention * (1.0 - hazard)
        area += length * (retention + r_end) / 2.0
        total += length
        risks.append(
            WindowRisk(
                start_s=start,
                end_s=end,
                hazard=hazard,
                retention_start=retention,
                retention_end=r_end,
                reasons=pred.reasons,
                contributions=pred.contributions,
            )
        )
        retention = r_end
        points.append((end, retention))
    return RetentionCurve(
        model_id=model.model_id,
        version=model.version,
        points=points,
        windows=risks,
        avg_view_fraction=(area / total) if total else 0.0,
    )

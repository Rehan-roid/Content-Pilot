"""Performance model: expected views relative to the creator's own baseline.

Predicts ``log2(views / creator_median_views)`` so a value of 1.0 means "about
2x your usual". Comparing against the creator's own history (not global view
counts) is what the research doc recommends for a fair signal. Output is shown
as a multiple with a range, never as a guaranteed number.
"""

from __future__ import annotations

from ml_engine.models import FeatureSpec, Prediction, ScoringModel


class PerformanceModel(ScoringModel):
    model_id = "performance_model"
    version = "0.1.0"
    bias = 0.0
    value_range = (-3.0, 3.0)
    prior_band = 0.12
    features = (
        FeatureSpec(
            "packaging_score",
            1.0,
            good="Strong title and thumbnail",
            bad="Packaging is likely to cost clicks",
        ),
        FeatureSpec(
            "hook_score",
            0.7,
            good="Hook should hold early viewers",
            bad="Weak hook will leak viewers early",
        ),
        FeatureSpec(
            "topic_demand",
            0.9,
            good="Topic has active demand",
            bad="Topic demand is soft right now",
        ),
        FeatureSpec(
            "competition", 0.6, invert=True, good="Little competition", bad="Crowded topic"
        ),
        FeatureSpec(
            "quality_score",
            0.3,
            good="Solid production quality",
            bad="Production quality may hold it back",
        ),
        FeatureSpec(
            "suitability", 0.5, good="Fits your audience well", bad="Weaker fit with your audience"
        ),
    )

    @staticmethod
    def as_multiple(pred: Prediction) -> tuple[float, float, float]:
        """Return (low, expected, high) view multiples versus the creator baseline."""
        lo = pred.lower if pred.lower is not None else pred.value
        hi = pred.upper if pred.upper is not None else pred.value
        return (round(2.0**lo, 2), round(2.0**pred.value, 2), round(2.0**hi, 2))

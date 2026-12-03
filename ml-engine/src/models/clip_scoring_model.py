"""Clip scoring model for repurposing candidates (Shorts / Reels).

Scores a 20-60 s moment on the four criteria in the research doc — hook
strength, self-contained idea, emotion, payoff — plus duration fit and energy.
"""

from __future__ import annotations

from ml_engine.models import FeatureSpec, ScoringModel


def duration_fit(seconds: float) -> float:
    """1.0 inside the 20-60 s sweet spot, decaying linearly outside it."""
    if 20.0 <= seconds <= 60.0:
        return 1.0
    if seconds < 20.0:
        return max(0.0, seconds / 20.0)
    return max(0.0, 1.0 - (seconds - 60.0) / 30.0)


class ClipScoringModel(ScoringModel):
    model_id = "clip_scoring_model"
    version = "0.1.0"
    bias = 0.5
    features = (
        FeatureSpec(
            "hook_strength",
            0.26,
            good="Opens on a strong hook",
            bad="Weak first line for a short",
        ),
        FeatureSpec(
            "self_contained",
            0.22,
            good="Makes sense without the full video",
            bad="Needs context from earlier in the video",
        ),
        FeatureSpec(
            "emotion",
            0.14,
            good="Clear emotional peak",
            bad="Emotionally flat",
        ),
        FeatureSpec(
            "payoff",
            0.20,
            good="Lands a payoff before it ends",
            bad="Ends before the payoff",
        ),
        FeatureSpec(
            "duration_fit",
            0.10,
            good="Ideal short-form length",
            bad="Too short or too long for Shorts",
        ),
        FeatureSpec(
            "energy",
            0.08,
            good="High audio/visual energy",
            bad="Low energy stretch",
        ),
    )

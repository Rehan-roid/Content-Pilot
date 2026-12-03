"""Suitability model: does this topic/video fit *this* creator and audience?

Used by topic ranking ("keeps suggestions relevant instead of generic") and by
the packaging-fit part of the virality score.
"""

from __future__ import annotations

from ml_engine.models import FeatureSpec, ScoringModel


class SuitabilityModel(ScoringModel):
    model_id = "suitability_model"
    version = "0.1.0"
    bias = 0.55
    features = (
        FeatureSpec(
            "niche_similarity",
            0.30,
            good="Sits squarely inside your niche",
            bad="Drifts away from what your audience follows you for",
        ),
        FeatureSpec(
            "past_topic_performance",
            0.22,
            lo=0.0,
            hi=2.0,
            good="Similar topics beat your channel average before",
            bad="Similar topics under-performed on your channel",
        ),
        FeatureSpec(
            "format_match",
            0.14,
            good="Matches a format that works for you",
            bad="Uses a format you have not proven yet",
        ),
        FeatureSpec(
            "title_overlap_ratio",
            0.14,
            good="Content delivers on the title's promise",
            bad="Content and title promise are loosely connected",
        ),
        FeatureSpec(
            "language_match",
            0.10,
            good="Matches your audience's language",
            bad="Language differs from your main audience",
        ),
        FeatureSpec(
            "length_deviation",
            0.10,
            lo=0.0,
            hi=1.0,
            invert=True,
            good="Length is in line with your best videos",
            bad="Length is far from what your audience usually watches",
        ),
    )

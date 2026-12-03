"""Demand model: how much viewers want a topic right now.

The research doc is explicit that YouTube search volume is not observable, so
demand is a *directional* estimate from proxies: Google Trends interest and
slope, autocomplete presence, small-channel breakout views, comment questions
and news recency. Output is 0-1.
"""

from __future__ import annotations

from ml_engine.models import FeatureSpec, ScoringModel


class DemandModel(ScoringModel):
    model_id = "demand_model"
    version = "0.1.0"
    bias = 0.5
    prior_band = 0.2  # proxies only: be honest about the spread
    features = (
        FeatureSpec(
            "trend_interest",
            0.26,
            lo=0,
            hi=100,
            good="High Google Trends interest",
            bad="Low search interest on Google Trends",
        ),
        FeatureSpec(
            "trend_slope",
            0.20,
            lo=-0.5,
            hi=0.5,
            good="Searches are rising",
            bad="Searches are declining",
        ),
        FeatureSpec(
            "autocomplete_hits",
            0.16,
            lo=0,
            hi=8,
            good="Shows up in YouTube search suggestions",
            bad="Rarely suggested by YouTube autocomplete",
        ),
        FeatureSpec(
            "small_channel_view_ratio",
            0.18,
            lo=0.0,
            hi=5.0,
            good="Small channels got well above their usual views on it",
            bad="Small channels did not break out on it",
        ),
        FeatureSpec(
            "comment_questions",
            0.10,
            lo=0,
            hi=15,
            good="Viewers are asking about it in comments",
            bad="Few viewer questions about it",
        ),
        FeatureSpec(
            "news_age_hours",
            0.10,
            lo=0,
            hi=168,
            invert=True,
            good="Fresh news is driving attention",
            bad="The news hook is getting old",
        ),
    )

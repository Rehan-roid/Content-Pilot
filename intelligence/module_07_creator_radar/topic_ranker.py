"""Rank candidate topics for a specific creator.

Combines, per topic: opportunity (demand vs competition), fit with *this*
creator (:class:`SuitabilityModel` over niche vocabulary and past
performance) and earning potential (RPM estimate), weighted by the creator's
goal. Near-duplicate topics are collapsed and every result keeps its reasons
and sources so the UI can "show the reasoning".

Turning a ranked topic into a styled video idea with angles and working titles
is the LLM's job (M4); this module decides *which* topics are worth it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from intelligence.module_07_creator_radar.demand_competition_scoring import (
    OpportunityScore,
    TopicSignals,
    score_opportunity,
)
from intelligence.module_07_creator_radar.rpm_estimator import RPMEstimate, estimate_rpm
from ml_engine.features.training_feature_builder import content_words, jaccard
from ml_engine.inference.predict import Predictor, get_predictor
from ml_engine.models import Prediction

RANKER_VERSION = "topic_ranker@0.1.0"

#: (opportunity, earning, suitability) weights per creator goal.
GOAL_WEIGHTS: Mapping[str, tuple[float, float, float]] = {
    "grow": (0.6, 0.1, 0.3),
    "earn": (0.45, 0.35, 0.2),
    "consistency": (0.5, 0.1, 0.4),
}


@dataclass
class CreatorProfile:
    niche: str
    language: str = "English"
    region: str | Mapping[str, float] = "US"
    goal: str = "grow"
    past_titles: list[str] = field(default_factory=list)
    #: title -> views multiple vs the creator's median, from creator_baselines
    past_title_multiples: Mapping[str, float] = field(default_factory=dict)
    observed_rpms: list[float] = field(default_factory=list)


@dataclass
class RankedTopic:
    topic: str
    score: int
    opportunity: OpportunityScore
    suitability: Prediction
    rpm: RPMEstimate
    reasons: list[str]
    sources: list[Mapping[str, str]]
    signal_kind: str

    @property
    def demand(self) -> float:
        return self.opportunity.demand.value

    @property
    def competition(self) -> float:
        return self.opportunity.competition.competition

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "score": self.score,
            "demand": round(self.demand, 3),
            "competition": round(self.competition, 3),
            "earning": round(self.rpm.earning_signal, 3),
            "suitability": round(self.suitability.value, 3),
            "rpm": self.rpm.to_dict(),
            "reasons": self.reasons,
            "sources": list(self.sources),
            "signal_kind": self.signal_kind,
            "ranker": RANKER_VERSION,
        }


def _suitability(topic: str, profile: CreatorProfile, predictor: Predictor) -> Prediction:
    topic_words = content_words(topic)
    vocab = content_words(profile.niche) | {
        w for t in profile.past_titles for w in content_words(t)
    }
    niche_words = content_words(profile.niche)
    if topic_words:
        share = len(topic_words & vocab) / len(topic_words)
        similarity = min(1.0, 0.25 + share + (0.2 if topic_words & niche_words else 0.0))
    else:
        similarity = 0.25
    similar_multiples = [
        m
        for t, m in profile.past_title_multiples.items()
        if jaccard(topic_words, content_words(t)) >= 0.25
    ]
    return predictor.predict(
        "suitability_model",
        {
            "niche_similarity": similarity,
            "past_topic_performance": max(similar_multiples) if similar_multiples else None,
            "language_match": 1.0,
        },
    )


def rank_topics(
    candidates: Sequence[TopicSignals],
    profile: CreatorProfile,
    *,
    k: int = 5,
    now: datetime | None = None,
    predictor: Predictor | None = None,
    duplicate_threshold: float = 0.6,
) -> list[RankedTopic]:
    predictor = predictor or get_predictor()
    w_opp, w_earn, w_fit = GOAL_WEIGHTS.get(profile.goal, GOAL_WEIGHTS["grow"])
    rpm = estimate_rpm(profile.niche, region=profile.region, observed_rpms=profile.observed_rpms)

    ranked: list[RankedTopic] = []
    for cand in candidates:
        if not cand.topic.strip():
            continue
        opp = score_opportunity(cand, now=now, predictor=predictor)
        fit = _suitability(cand.topic, profile, predictor)
        raw = w_opp * opp.opportunity + w_earn * rpm.earning_signal + w_fit * fit.value
        # Scale so a strong-on-everything topic lands in the 80s-90s, not pinned at 100.
        score = max(0, min(100, int(round(100 * (0.15 + 0.85 * raw)))))
        reasons = list(opp.reasons)
        if fit.value >= 0.65:
            reasons.append("Fits what your audience already watches")
        elif fit.value < 0.45:
            reasons.append("Further from your usual topics")
        if profile.goal == "earn" and rpm.earning_signal >= 0.6:
            reasons.append(f"Above-average RPM niche (est. ${rpm.low:.0f}-${rpm.high:.0f})")
        ranked.append(
            RankedTopic(
                cand.topic, score, opp, fit, rpm, reasons[:4], cand.sources, cand.signal_kind
            )
        )

    ranked.sort(key=lambda r: r.score, reverse=True)
    kept: list[RankedTopic] = []
    for r in ranked:
        words = content_words(r.topic)
        if any(jaccard(words, content_words(x.topic)) >= duplicate_threshold for x in kept):
            continue
        kept.append(r)
        if len(kept) >= k:
            break
    return kept

"""Creator Radar: demand, competition, RPM and topic ranking."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intelligence.module_07_creator_radar.demand_competition_scoring import (
    TopicSignals,
    analyse_competition,
    score_opportunity,
)
from intelligence.module_07_creator_radar.rpm_estimator import estimate_rpm
from intelligence.module_07_creator_radar.topic_ranker import CreatorProfile, rank_topics

NOW = datetime(2026, 12, 3, tzinfo=UTC)


def test_rpm_estimates():
    finance = estimate_rpm("personal finance")
    gaming = estimate_rpm("gaming")
    assert finance.mid > gaming.mid
    assert finance.low <= finance.mid <= finance.high
    assert estimate_rpm("gaming", shorts=True).mid < gaming.mid
    assert estimate_rpm("gaming", region="IN").mid < gaming.mid
    assert 0 <= finance.earning_signal <= 1


def test_observed_rpms_pull_estimate():
    assert estimate_rpm("gaming", observed_rpms=[20.0] * 10).mid > estimate_rpm("gaming").mid


def test_competition_grows_with_crowding():
    empty = analyse_competition("starship", [], now=NOW)
    crowded = analyse_competition(
        "starship",
        [
            {
                "title": f"Starship launch {i}",
                "published_at": "2026-11-01T00:00:00Z",
                "views": 1000,
                "channel_subscribers": 1_000_000,
            }
            for i in range(30)
        ],
        now=NOW,
    )
    assert crowded.competition > empty.competition


def test_opportunity_prefers_rising_demand():
    hot = score_opportunity(
        TopicSignals(topic="starship", trend_interest=90, trend_slope=0.3), now=NOW
    )
    cold = score_opportunity(
        TopicSignals(topic="old topic", trend_interest=5, trend_slope=-0.3), now=NOW
    )
    assert hot.opportunity > cold.opportunity
    assert hot.reasons


def test_rank_topics_dedupes_and_limits():
    profile = CreatorProfile(
        niche="space science",
        language="English",
        region="US",
        goal="grow",
        past_titles=["Why rockets explode"],
        past_title_multiples={"Why rockets explode": 2.0},
    )
    cands = [
        TopicSignals(topic="starship launch", trend_interest=80),
        TopicSignals(topic="starship launch", trend_interest=79),
        TopicSignals(topic="black holes", trend_interest=50),
        TopicSignals(topic="mars rover", trend_interest=40),
    ]
    ranked = rank_topics(cands, profile, k=3, now=NOW)
    topics = [r.topic for r in ranked]
    assert len(topics) == len(set(topics)) <= 3
    assert [r.score for r in ranked] == sorted((r.score for r in ranked), reverse=True)
    assert all(0 <= r.score <= 100 for r in ranked)
    assert ranked[0].to_dict()["topic"] == topics[0]


@pytest.mark.parametrize("goal", ["grow", "earn"])
def test_each_goal_ranks(goal):
    profile = CreatorProfile(niche="personal finance", language="English", region="US", goal=goal)
    ranked = rank_topics([TopicSignals(topic="index funds", trend_interest=60)], profile, now=NOW)
    assert ranked and ranked[0].rpm is not None

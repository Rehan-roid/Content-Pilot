"""Recommendation rules and ranking."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intelligence.module_01_content_intelligence.quality_scoring import score_video
from intelligence.module_04_packaging_intelligence.thumbnail_scoring import score_thumbnail
from intelligence.module_04_packaging_intelligence.variant_heuristic_scoring import score_title
from intelligence.module_05_retention_intelligence.pipeline import analyse_retention
from ranking import priority_ranker
from ranking.opportunity_ranker import daily_ideas, rank_feed_items
from ranking.recommendation_ranker import RecommendationRanker
from rules import Recommendation, content_rules, packaging_rules, retention_rules

TITLE = "Why rockets explode"
NOW = datetime(2026, 12, 3, 12, tzinfo=UTC)


@pytest.fixture
def summary():
    return {
        "duration_seconds": 120,
        "height": 720,
        "fps": 30,
        "has_audio": True,
        "window_seconds": 10,
        "visual_motion_windows": [0.05] * 12,
        "audio_rms_windows": [0.05] * 12,
        "silence_ratio": 0.1,
        "static_stretch_windows": [(60, 90)],
        "title": TITLE,
        "transcript_segments": [
            {"start_seconds": 0, "end_seconds": 8, "text": "Hey guys welcome back to the channel"},
            {
                "start_seconds": 8,
                "end_seconds": 30,
                "text": "today we talk about stuff and other things",
            },
            {
                "start_seconds": 30,
                "end_seconds": 110,
                "text": "Why do rockets explode? Fuel pressure spikes",
            },
            {
                "start_seconds": 110,
                "end_seconds": 120,
                "text": "so remember: pressure is why rockets explode",
            },
        ],
    }


def rec(
    rule="r",
    action="Do a thing",
    impact=0.5,
    confidence=0.5,
    effort=0.3,
    at_s=None,
    category="content",
):
    return Recommendation(
        rule=rule,
        category=category,
        action=action,
        reason="because",
        impact=impact,
        confidence=confidence,
        effort=effort,
        at_s=at_s,
    )


def test_recommendation_value_and_fix_shape():
    r = rec(impact=0.8, confidence=0.5, effort=0.4, at_s=12.4)
    assert r.value == pytest.approx(0.8 * 0.5 / 1.0)
    fix = r.to_fix()
    assert set(fix) >= {"at_s", "text", "priority"}
    assert fix["at_s"] == 12


def test_priority_ranker_orders_and_dedupes():
    recs = [
        rec("a", "Cut the long greeting", impact=0.9, at_s=0),
        rec("b", "Cut the long greeting now", impact=0.8, at_s=2),
        rec("c", "Add b-roll", impact=0.3, at_s=60),
    ]
    ranked = priority_ranker.rank(recs)
    assert [r.rule for r in ranked] == ["a", "c"]
    assert ranked[0].priority == 1
    assert len(priority_ranker.top_fixes(recs * 3, k=3)) <= 3


def test_content_and_retention_rules(summary):
    report = analyse_retention(summary)
    virality = score_video(summary, report, title=TITLE)
    content = content_rules.evaluate(virality, report)
    retention = retention_rules.evaluate(report)
    rules = {r.rule for r in content + retention}
    assert any("intro" in r or "greeting" in r or "hook" in r for r in rules)
    assert any(r.at_s is not None and 55 <= r.at_s <= 90 for r in retention)
    assert all(0 <= r.impact <= 1 and 0 <= r.confidence <= 1 for r in content + retention)


def test_packaging_rules_suggest_better_variant():
    current = score_title("video")
    alt = score_title("Why SpaceX Rockets Explode: 3 Fuel Mistakes")
    recs = packaging_rules.evaluate(current, None, [alt])
    assert any(r.rule == "packaging.title.better_variant" for r in recs)
    thumb = score_thumbnail({"small_readability_score": 0.1, "bottom_right_clutter": 0.5})
    assert any(
        r.rule.startswith("packaging.thumbnail.") for r in packaging_rules.evaluate(None, thumb)
    )


def test_ranker_diversifies_categories():
    actions = ["Tighten the opening", "Add chapter markers", "Raise audio levels", "Trim the outro"]
    recs = [rec(f"c{i}", a, impact=0.9 - i * 0.01) for i, a in enumerate(actions)]
    recs.append(rec("p", "packaging fix", impact=0.7, category="packaging"))
    out = RecommendationRanker(diversity=0.3).rank(recs)
    assert "packaging" in {r.category for r in out.items[:3]}
    assert len(out.top_fixes) == 3


def test_for_video_end_to_end(summary):
    report = analyse_retention(summary)
    virality = score_video(summary, report, title=TITLE)
    out = RecommendationRanker().for_video(virality, report, title=score_title(TITLE))
    assert out.items
    assert [r.priority for r in out.items] == sorted(r.priority for r in out.items)
    assert out.to_dict()


def test_feed_ranking_prefers_relevant_and_fresh():
    items = [
        {
            "title": "NASA rocket launch delayed",
            "url": "u1",
            "published_at": "2026-12-03T10:00:00Z",
        },
        {"title": "Celebrity gossip roundup", "url": "u2", "published_at": "2026-12-03T11:00:00Z"},
        {"title": "Rocket engine test report", "url": "u3", "published_at": "2026-11-20T10:00:00Z"},
    ]
    ranked = rank_feed_items(items, niche="rocket space", now=NOW)
    assert ranked[0].url == "u1"
    assert ranked[0].breaking
    assert ranked[-1].url == "u2"
    assert all(f.angle for f in ranked)


def test_daily_ideas_caps_news():
    feed = rank_feed_items(
        [
            {
                "title": f"Rocket story {i} {w}",
                "url": f"u{i}",
                "published_at": "2026-12-03T10:00:00Z",
            }
            for i, w in enumerate(["alpha", "beta", "gamma", "delta"])
        ],
        niche="rocket",
        now=NOW,
    )
    ideas = daily_ideas([], feed, k=5)
    assert sum(1 for i in ideas if i.kind == "news") <= 2

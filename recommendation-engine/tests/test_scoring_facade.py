"""ScoringIntelligence: the facade M3's backend calls (ScoringIntelligencePort).

These tests use plain objects shaped like the backend's feature summaries, so
they run without the backend package installed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from ranking.recommendation_ranker import (
    ScoringIntelligence,
    get_scoring_intelligence,
    signal_label,
)


@pytest.fixture(scope="module")
def si() -> ScoringIntelligence:
    return get_scoring_intelligence()


@pytest.fixture
def video():
    return SimpleNamespace(
        duration_seconds=300,
        width=1920,
        height=1080,
        fps=30,
        has_audio=True,
        window_seconds=5,
        audio_rms_windows=[0.05] * 60,
        visual_motion_windows=[0.004] * 4 + [0.05] * 56,
        silence_ratio=0.3,
        static_stretch_windows=[(120.0, 150.0)],
        peak_windows=[(200.0, 205.0, 0.9), (60.0, 65.0, 0.6)],
        title="How rockets really work",
        niche="space science",
    )


def test_signal_label():
    assert signal_label(0.9) == "High"
    assert signal_label(0.5) == "Medium"
    assert signal_label(0.1) == "Low"


def test_video_analysis(si, video):
    a = si.evaluate_video_analysis(video)
    assert 0 <= a.overall_score <= 100
    assert [b["key"] for b in a.breakdown] == ["hook", "pacing", "packaging", "demand", "quality"]
    assert a.fixes and all({"at_s", "text", "priority"} <= set(f) for f in a.fixes)
    assert any(d["risk"] == "high" and d["start_s"] <= 120 < d["end_s"] for d in a.dropoff)


def test_script_analysis_flags_greeting(si):
    s = SimpleNamespace(
        word_count=600,
        estimated_duration_s=240,
        sentence_count=40,
        has_early_hook=False,
        has_greeting_fluff=True,
        title_overlap_ratio=0.2,
        repetition_ratio=0.2,
        section_word_counts=[100, 200, 200, 100],
        hook_excerpt="Hey guys welcome back",
        payoff_in_last_quarter=False,
        title="Why rockets explode",
    )
    b = si.evaluate_script_analysis(s)
    assert 0 <= b.overall_score <= 100
    assert any("greeting" in f["text"].lower() for f in b.fixes)


def test_thumbnail(si):
    t = SimpleNamespace(
        width=1280,
        height=720,
        aspect_ratio=1.78,
        contrast_spread=0.5,
        light_bg_contrast=0.3,
        dark_bg_contrast=0.3,
        center_focus_ratio=1.2,
        small_readability_score=0.6,
        bottom_right_clutter=0.35,
        face_count=0,
        max_face_area_ratio=0,
        text_edge_density=0.1,
        estimated_word_load=7,
    )
    c = si.evaluate_thumbnail(t)
    assert 0 <= c.overall <= 100
    assert {x["key"]: x["status"] for x in c.checks}["timestamp"] == "fail"


def test_clips_ranked_by_peak(si, video):
    clips = si.score_clips(video, niche="space science", language="English")
    assert clips
    assert clips[0].start_s <= 200 <= clips[0].end_s
    assert [c.score for c in clips] == sorted((c.score for c in clips), reverse=True)


def test_ideas(si):
    ideas = si.score_ideas(
        niche="space science",
        language="English",
        goal="grow",
        channel_name="Orbit",
        best_recent_title="Why rockets fly",
        trends=[
            {"topic": "starship launch", "interest_score": 0.8, "url": "https://trends.example/x"},
            {"topic": "black holes", "interest_score": 55},
        ],
        news=[
            {
                "title": "NASA announces new Mars mission",
                "source": "Wire",
                "url": "https://example.com/n",
                "published_at": "2026-12-02T10:00:00Z",
            }
        ],
        competing_videos=[
            {
                "title": "Starship launch explained",
                "published_at": "2026-10-01T00:00:00Z",
                "views": 200000,
                "channel_subscribers": 40000,
            }
        ],
    )
    assert ideas
    assert [i.score for i in ideas] == sorted((i.score for i in ideas), reverse=True)
    for idea in ideas:
        assert idea.why
        assert idea.demand.label in {"Low", "Medium", "High"}

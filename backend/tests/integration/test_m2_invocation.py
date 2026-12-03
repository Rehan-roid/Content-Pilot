"""M2 must be invoked by M3, not merely present in the repository.

These tests fail if the backend silently degrades to its own scoring engine,
which is the failure mode the integration work exists to remove.
"""

from __future__ import annotations

from app.recommendations import is_available
from app.services.adapters import resolve_scoring_intelligence
from app.services.engines.scoring_engine import LocalScoringIntelligence
from app.services.ports import VideoFeatureSummary


def test_m2_sources_are_importable() -> None:
    assert is_available(), "M2 engines could not be imported from the repository"


def test_backend_resolves_m2_instead_of_the_local_fallback() -> None:
    engine = resolve_scoring_intelligence()
    assert not isinstance(engine, LocalScoringIntelligence)
    assert type(engine).__module__ == "ranking.recommendation_ranker"
    assert type(engine).__name__ == "ScoringIntelligence"


def test_video_analysis_uses_m2_scoring() -> None:
    features = VideoFeatureSummary(
        duration_seconds=42.0,
        width=1080,
        height=1920,
        fps=30.0,
        has_audio=True,
        window_seconds=6,
        audio_rms_windows=[0.02, 0.05, 0.04, 0.01, 0.06, 0.05, 0.03],
        visual_motion_windows=[0.02, 0.09, 0.08, 0.01, 0.02, 0.07, 0.06],
        silence_ratio=0.18,
        static_stretch_windows=[(18.0, 30.0)],
        peak_windows=[(2.0, 8.0, 0.7)],
        title="Three cuts that fixed my retention",
        niche="Creator education",
    )

    engine = resolve_scoring_intelligence()
    result = engine.evaluate_video_analysis(features)

    assert 0 <= result.overall_score <= 100
    assert result.duration_s == 42.0
    assert [part["key"] for part in result.breakdown] == [
        "hook",
        "pacing",
        "packaging",
        "demand",
        "quality",
    ]
    assert all(0 <= part["score"] <= 100 and part["note"] for part in result.breakdown)
    assert result.fixes
    assert all({"at_s", "text", "priority"} <= set(fix) for fix in result.fixes)
    assert result.dropoff

    again = engine.evaluate_video_analysis(features)
    assert again.overall_score == result.overall_score


def test_script_and_thumbnail_are_scored_by_m2() -> None:
    from app.services.ports import ScriptFeatureSummary, ThumbnailFeatureSummary

    engine = resolve_scoring_intelligence()

    script = engine.evaluate_script_analysis(
        ScriptFeatureSummary(
            word_count=180,
            estimated_duration_s=72.0,
            sentence_count=12,
            has_early_hook=True,
            has_greeting_fluff=False,
            title_overlap_ratio=0.4,
            repetition_ratio=0.05,
            section_word_counts=[30, 60, 50, 40],
            hook_excerpt="Why did the port vanish?",
            payoff_in_last_quarter=True,
            title="The port that built the city",
        )
    )
    assert 0 <= script.overall_score <= 100
    assert len(script.breakdown) == 5

    thumb = engine.evaluate_thumbnail(
        ThumbnailFeatureSummary(
            width=1280,
            height=720,
            aspect_ratio=1.78,
            contrast_spread=0.55,
            light_bg_contrast=0.6,
            dark_bg_contrast=0.5,
            center_focus_ratio=0.62,
            small_readability_score=0.7,
            bottom_right_clutter=0.1,
            face_count=1,
            max_face_area_ratio=0.18,
            text_edge_density=0.12,
            estimated_word_load=4,
            title="Forgotten port",
        )
    )
    assert 0 <= thumb.overall <= 100
    assert len(thumb.checks) == 6

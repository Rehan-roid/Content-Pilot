"""Packaging Intelligence: title variants and thumbnail checks."""

from __future__ import annotations

from intelligence.module_04_packaging_intelligence.thumbnail_scoring import ramp, score_thumbnail
from intelligence.module_04_packaging_intelligence.variant_heuristic_scoring import (
    detect_angle,
    rank_variants,
    score_title,
)

GOOD_THUMB = {
    "width": 1280,
    "height": 720,
    "aspect_ratio": 1.78,
    "contrast_spread": 0.7,
    "light_bg_contrast": 0.6,
    "dark_bg_contrast": 0.6,
    "center_focus_ratio": 1.8,
    "small_readability_score": 0.9,
    "bottom_right_clutter": 0.05,
    "face_count": 1,
    "max_face_area_ratio": 0.2,
    "text_edge_density": 0.08,
    "estimated_word_load": 3,
}


def test_specific_title_beats_vague_title():
    good = score_title("Why SpaceX Rockets Explode: 3 Fuel Mistakes", topic="rockets")
    vague = score_title("video", topic="rockets")
    assert good.score > vague.score
    assert all(c.status in {"pass", "warn", "fail"} for c in good.checks)


def test_clickbait_penalised():
    assert (
        score_title("How rocket engines work").score
        > score_title("YOU WON'T BELIEVE THIS!!! SHOCKING!!!").score
    )


def test_detect_angle():
    assert detect_angle("How rocket engines work") != detect_angle("5 rocket myths")


def test_rank_variants_removes_near_duplicates():
    ranked = rank_variants(
        [
            "How rocket engines work",
            "How rocket engines work!",
            "5 rocket engine myths",
            "Why rockets explode",
        ]
    )
    titles = [r.title for r in ranked]
    assert len(titles) == 3
    assert not {"How rocket engines work", "How rocket engines work!"} <= set(titles)


def test_ramp():
    assert ramp(0, 0, 1) == 0
    assert ramp(1, 0, 1) == 1
    assert ramp(0.5, 1, 0) == 0.5


def test_thumbnail_checks():
    good = score_thumbnail(GOOD_THUMB)
    bad = score_thumbnail(
        dict(
            GOOD_THUMB,
            small_readability_score=0.1,
            bottom_right_clutter=0.5,
            estimated_word_load=12,
            contrast_spread=0.1,
            face_count=0,
        )
    )
    assert good.overall > bad.overall
    statuses = {c["key"]: c["status"] for c in bad.check_dicts()}
    assert statuses["readability"] == "fail"
    assert statuses["timestamp"] == "fail"
    assert {c.key for c in good.checks} == {
        "readability",
        "focus",
        "text",
        "face",
        "contrast",
        "timestamp",
    }

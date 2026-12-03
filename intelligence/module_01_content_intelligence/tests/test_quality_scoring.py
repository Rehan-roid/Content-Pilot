"""Content Intelligence: virality-potential score and its breakdown."""

from __future__ import annotations

from intelligence.module_01_content_intelligence.quality_scoring import (
    WEIGHTS,
    score_script,
    score_video,
)
from intelligence.module_05_retention_intelligence.pipeline import analyse_retention

TITLE = "Why rockets explode"


def make_summary(**over):
    base = {
        "duration_seconds": 120,
        "height": 1080,
        "fps": 30,
        "has_audio": True,
        "window_seconds": 10,
        "visual_motion_windows": [0.05] * 12,
        "audio_rms_windows": [0.05] * 12,
        "silence_ratio": 0.05,
        "static_stretch_windows": [],
        "transcript_segments": [
            {
                "start_seconds": 0,
                "end_seconds": 10,
                "text": "Why do rockets explode? Here is the fuel secret.",
            },
            {
                "start_seconds": 10,
                "end_seconds": 110,
                "text": "rocket engines explode because fuel pressure spikes",
            },
            {
                "start_seconds": 110,
                "end_seconds": 120,
                "text": "so remember: pressure is why rockets explode",
            },
        ],
        "title": TITLE,
    }
    base.update(over)
    return base


def test_weights_sum_to_one():
    assert abs(sum(WEIGHTS.values()) - 1) < 1e-9


def test_breakdown_shape():
    s = make_summary()
    v = score_video(s, analyse_retention(s), title=TITLE, topic_demand=0.7)
    assert [b["key"] for b in v.breakdown()] == ["hook", "pacing", "packaging", "demand", "quality"]
    assert 0 <= v.overall <= 100
    assert all(b["note"] for b in v.breakdown())
    assert v.to_dict()["label"] == "potential"


def test_weak_video_scores_lower():
    good = make_summary()
    weak = make_summary(
        height=360,
        silence_ratio=0.5,
        static_stretch_windows=[(0, 120)],
        transcript_segments=[
            {"start_seconds": 0, "end_seconds": 30, "text": "Hey guys welcome back to the channel"}
        ],
    )
    g = score_video(good, analyse_retention(good), title=TITLE).overall
    w = score_video(weak, analyse_retention(weak), title=TITLE).overall
    assert g > w


def test_unmeasured_demand_is_neutral():
    s = make_summary()
    v = score_video(s, analyse_retention(s), title=TITLE)
    assert next(b for b in v.breakdown() if b["key"] == "demand")["score"] == 60


def test_script_score():
    script = (
        "Why do rockets explode? Fuel pressure. Engines explode because pressure spikes. "
        "So remember pressure."
    )
    v = score_script(script, analyse_retention(script=script, title=TITLE), title=TITLE)
    assert 0 <= v.overall <= 100

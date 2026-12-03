"""Retention Intelligence: predicted risk, weak segments, payoff, actual curves."""

from __future__ import annotations

import pytest
from intelligence.module_05_retention_intelligence.actual_dropoff import (
    average_view_fraction,
    find_drops,
    to_seconds,
)
from intelligence.module_05_retention_intelligence.payoff_check import check_payoff
from intelligence.module_05_retention_intelligence.pipeline import analyse_retention
from intelligence.module_05_retention_intelligence.replay_patterns import find_replays
from intelligence.module_05_retention_intelligence.retention_explanations import fmt_ts
from intelligence.module_05_retention_intelligence.weak_segment_detection import (
    detect_weak_segments,
)
from ml_engine.features.training_feature_builder import retention_windows

TITLE = "Why rockets explode"
SEGMENTS = [
    {"start_seconds": 0, "end_seconds": 8, "text": "Hey guys welcome back to the channel"},
    {"start_seconds": 8, "end_seconds": 30, "text": "today we talk about stuff and other things"},
    {
        "start_seconds": 30,
        "end_seconds": 50,
        "text": "Why do rockets explode? The rocket fuel secret",
    },
    {
        "start_seconds": 50,
        "end_seconds": 110,
        "text": "rocket engines explode because fuel pressure spikes",
    },
    {
        "start_seconds": 110,
        "end_seconds": 120,
        "text": "so that is why rockets explode, remember pressure",
    },
]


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
        "transcript_segments": SEGMENTS,
        "title": TITLE,
    }


def test_fmt_ts():
    assert fmt_ts(75) == "1:15"
    assert fmt_ts(3725) == "1:02:05"


def test_predicted_report_flags_intro_and_static(summary):
    report = analyse_retention(summary)
    assert report.label == "predicted"
    high = [d for d in report.dropoff() if d["risk"] == "high"]
    assert any(d["start_s"] == 0 for d in high)
    assert any(d["start_s"] <= 60 < d["end_s"] for d in high)
    for d in report.dropoff():
        assert d["reason"]
        assert (d["fix"] is None) == (d["risk"] == "low")


def test_weak_segments(summary):
    windows = retention_windows(summary, title=TITLE)
    kinds = {w.kind for w in detect_weak_segments(windows, title=TITLE)}
    assert {"greeting_intro", "static", "slow_intro"} <= kinds


def test_payoff_delivered_vs_off_topic_title(summary):
    windows = retention_windows(summary, title=TITLE)
    assert check_payoff(windows, title=TITLE, duration_s=120).status != "missing"
    other = check_payoff(windows, title="Best pasta recipes in Italy", duration_s=120)
    assert other.status != "on_time"


def test_script_analysis():
    report = analyse_retention(
        script="Hello everyone. Today rockets. Why do rockets explode? "
        "Fuel pressure is the secret. "
        "So that is why, remember.",
        title=TITLE,
    )
    assert report.duration_s > 0
    assert report.payoff is not None


def test_actual_curve_drops():
    # x values given as a fraction of the video (0..1) are converted to seconds.
    pts = [(i / 20, 1.0 - 0.01 * i) for i in range(21)]
    pts = [(x, y - (0.15 if i >= 10 else 0.0)) for i, (x, y) in enumerate(pts)]
    secs = to_seconds(pts, 200)
    assert secs[-1][0] == pytest.approx(200)
    drops = find_drops(pts, 200)
    assert drops
    assert drops[0].start_s <= 100 <= drops[0].end_s + 10
    assert 0 < average_view_fraction(secs, 200) < 1


def test_replay_spike():
    curve = [(i * 10.0, 0.6) for i in range(21)]
    curve[8] = (80.0, 0.75)
    spikes = find_replays(curve, 200)
    assert spikes
    assert spikes[0].start_s <= 80 <= spikes[0].end_s


def test_actual_curve_switches_label(summary):
    curve = [(t, max(0.2, 1 - t / 150)) for t in range(0, 121, 10)]
    report = analyse_retention(summary, actual_curve=curve)
    assert report.label == "actual"
    assert report.comparison is not None
    assert report.to_dict()["label"] == "actual"

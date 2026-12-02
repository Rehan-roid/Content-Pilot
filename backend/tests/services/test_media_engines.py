from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw

from app.services.engines.media_features import LocalFeatureExtractor
from app.services.engines.scoring_engine import LocalScoringIntelligence
from tests.conftest import create_test_video


def _sample_thumbnail_bytes() -> bytes:
    img = Image.new("RGB", (640, 360), color=(18, 24, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([160, 60, 480, 300], fill=(245, 190, 65))
    draw.ellipse([240, 100, 400, 260], fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_thumbnail_feature_extraction_and_scoring() -> None:
    extractor = LocalFeatureExtractor()
    scoring = LocalScoringIntelligence()

    feats = extractor.extract_thumbnail_features(
        _sample_thumbnail_bytes(),
        title="How 5,000 dabbawalas deliver lunch",
    )
    assert feats.width == 640
    assert feats.height == 360
    result = scoring.evaluate_thumbnail(feats)
    assert 0 <= result.overall <= 100
    keys = {c["key"] for c in result.checks}
    assert keys == {"readability", "focus", "text", "face", "contrast", "timestamp"}


def test_script_analysis_scoring() -> None:
    extractor = LocalFeatureExtractor()
    scoring = LocalScoringIntelligence()

    script = (
        "Hey guys welcome back to my channel! Today we will talk about something interesting. "
        "Mumbai dabbawalas run a huge lunch network across the city every single morning. "
        "Each tiffin passes through four pairs of hands using a three-part colour code on the lid. "
        "As a result, their error rate stays near zero even without GPS or apps."
    )
    feats = extractor.extract_script_features(
        script,
        title="Mumbai dabbawala delivery secret",
        niche="Indian history",
    )
    assert feats.has_greeting_fluff is True
    assessment = scoring.evaluate_script_analysis(feats)
    assert 0 <= assessment.overall_score <= 100
    assert len(assessment.breakdown) == 5
    assert assessment.dropoff[0]["start_s"] == 0.0
    assert assessment.dropoff[-1]["end_s"] == assessment.duration_s


def test_video_feature_extraction_and_clips_with_ffmpeg(tmp_path: Path) -> None:
    video_path = create_test_video(tmp_path / "sample.mp4", duration_s=32)
    if video_path is None:
        return

    extractor = LocalFeatureExtractor()
    scoring = LocalScoringIntelligence()
    feats = extractor.extract_video_features(
        str(video_path),
        title="Sample long video",
        niche="Tech & AI",
    )
    assert feats.duration_seconds >= 28.0
    assert feats.width == 320

    analysis = scoring.evaluate_video_analysis(feats)
    assert 0 <= analysis.overall_score <= 100
    assert len(analysis.breakdown) == 5

    clips = scoring.score_clips(feats, niche="Tech & AI", language="English")
    assert len(clips) >= 1
    assert clips[0].end_s - clips[0].start_s >= 24.0

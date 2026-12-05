from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.core.config import Settings
from app.db.models import ProcessingJob
from app.db.session import get_runtime
from app.features import M1FeatureExtractor, get_feature_extractor
from app.features.m1_adapter import FeatureExtractionUnavailableError
from app.services.adapters import resolve_feature_extractor
from app.services.engines.media_features import LocalFeatureExtractor
from app.services.engines.scoring_engine import LocalScoringIntelligence
from app.services.ports import VideoFeatureSummary


def _create_opencv_test_video(dest: Path, *, duration_s: int = 26, fps: int = 10) -> Path:
    """Create a real playable AVI video using OpenCV with changing scenes (no ffmpeg needed)."""
    width, height = 320, 180
    fourcc = cv2.VideoWriter.fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(dest), fourcc, float(fps), (width, height))
    assert writer.isOpened(), "OpenCV VideoWriter failed to open"
    try:
        total_frames = duration_s * fps
        for idx in range(total_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            # Alternate bright/dark scenes every 5s so SceneDetector & motion detect real changes
            phase = (idx // (fps * 5)) % 3
            if phase == 0:
                frame[:, :] = (220, 180, 40)
            elif phase == 1:
                frame[:, :] = (30, 50, 200)
            else:
                frame[:, :] = (40, 210, 90)
            x = (idx * 7) % (width - 40)
            cv2.rectangle(frame, (x, 40), (x + 40, 140), (255, 255, 255), -1)
            writer.write(frame)
    finally:
        writer.release()
    assert dest.exists() and dest.stat().st_size > 0
    return dest


def test_adapter_resolves_real_m1_engine_without_downloads(test_settings: Settings) -> None:
    extractor = resolve_feature_extractor(test_settings)
    assert isinstance(extractor, M1FeatureExtractor)
    assert not isinstance(extractor, LocalFeatureExtractor)

    _, ai_settings, builder = extractor._ensure_initialized()
    assert ai_settings.offline_mode is True
    assert ai_settings.allow_model_download is False
    assert ai_settings.device == "cpu"
    assert ai_settings.model_dir == test_settings.model_dir
    assert builder.schema_version == "2a.1"

    singleton_a = get_feature_extractor()
    singleton_b = get_feature_extractor()
    assert singleton_a is singleton_b


def test_end_to_end_video_analysis_repurposing_and_persistence(
    client: TestClient,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required for end-to-end clip rendering")
    video_path = _create_opencv_test_video(tmp_path / "creator_draft.avi", duration_s=26)

    # 1. Upload real video to /api/v1/analysis
    with video_path.open("rb") as fh:
        start_resp = client.post(
            "/api/v1/analysis",
            files={"file": ("creator_draft.avi", fh, "video/avi")},
            data={"title": "How 3 scene cuts boost retention", "niche": "Tech & AI"},
        )
    assert start_resp.status_code == 202
    job_id = start_resp.json()["id"]
    assert job_id.startswith("anl_")

    # 2. Poll analysis result
    result_resp = client.get(f"/api/v1/analysis/{job_id}")
    assert result_resp.status_code == 200
    body = result_resp.json()
    assert body["id"] == job_id
    assert body["status"] == "done"
    assert body["progress"] == 1.0
    assert 0 <= body["overall_score"] <= 100
    assert body["duration_s"] >= 25.0
    assert len(body["breakdown"]) == 5
    assert len(body["dropoff"]) >= 4
    assert body["error"] is None

    # 3. Verify persisted M1 multimodal feature_bundle in DB
    runtime = get_runtime(test_settings)
    with runtime.session_factory() as db:
        job = db.scalar(select(ProcessingJob).where(ProcessingJob.id == job_id))
        assert job is not None
        assert isinstance(job.result_json, dict)
        bundle = job.result_json.get("feature_bundle")
        assert isinstance(bundle, dict)
        assert bundle["schema_version"] == "2a.1"
        assert bundle["media_id"] == job_id
        assert "video" in bundle["modalities"]
        assert "vision" in bundle["modalities"]
        assert "fusion" in bundle["modalities"]
        assert bundle["metadata"]["width"] == 320
        assert bundle["metadata"]["height"] == 180
        assert len(bundle["frames"]) >= 25
        assert all("output_path" not in frame for frame in bundle["frames"])
        assert len(bundle["aligned_windows"]) >= 1
        assert all("provenance" in rec for rec in bundle["records"])
        assert bundle["extraction_status"]["video_metadata"]["status"] == "available"
        assert bundle["extraction_status"]["visual_features"]["status"] == "available"
        assert bundle["extraction_status"]["timestamp_alignment"]["status"] == "available"
        # Optional models/binaries unavailable in this env must be explicitly recorded, never faked
        assert isinstance(bundle["unavailable_features"], list)
        assert len(bundle["unavailable_features"]) >= 1

    # 4. Upload real video to /api/v1/repurposing
    with video_path.open("rb") as fh:
        rep_start = client.post(
            "/api/v1/repurposing",
            files={"file": ("creator_draft.avi", fh, "video/avi")},
        )
    assert rep_start.status_code == 202
    rep_id = rep_start.json()["id"]

    rep_resp = client.get(f"/api/v1/repurposing/{rep_id}")
    assert rep_resp.status_code == 200
    rep_body = rep_resp.json()
    assert rep_body["status"] == "done", rep_body
    assert len(rep_body["clips"]) >= 1

    with runtime.session_factory() as db:
        rep_job = db.scalar(select(ProcessingJob).where(ProcessingJob.id == rep_id))
        assert rep_job is not None
        assert isinstance(rep_job.result_json, dict)
        assert "feature_bundle" in rep_job.result_json


def test_scoring_boundary_receives_genuine_m1_summary(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    video_path = _create_opencv_test_video(tmp_path / "boundary.avi", duration_s=26)
    extractor = M1FeatureExtractor(test_settings)
    summary, bundle = extractor.extract_video_with_bundle(
        str(video_path),
        title="Boundary test",
        niche="Creator education",
        media_id="boundary-test",
    )

    assert isinstance(summary, VideoFeatureSummary)
    assert summary.duration_seconds >= 25.0
    assert summary.width == 320
    assert summary.height == 180
    assert summary.window_seconds == 5
    assert len(summary.visual_motion_windows) >= 5
    # No audio stream in AVI -> audio_rms_windows must stay empty (never invented)
    assert summary.has_audio is False
    assert summary.audio_rms_windows == []
    assert bundle["metadata"]["width"] == 320

    scoring = LocalScoringIntelligence()
    analysis = scoring.evaluate_video_analysis(summary)
    assert 0 <= analysis.overall_score <= 100
    clips = scoring.score_clips(summary, niche="Creator education", language="English")
    assert len(clips) >= 1


def test_authorization_and_failure_handling_paths(
    client: TestClient,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    # Empty file rejected cleanly with 400
    empty_resp = client.post(
        "/api/v1/analysis",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert empty_resp.status_code == 400
    assert empty_resp.json()["code"] == "empty_file"

    # Corrupt video fails background job gracefully without fabricating scores
    bad_resp = client.post(
        "/api/v1/analysis",
        files={"file": ("corrupt.mp4", b"not-a-valid-video-stream", "video/mp4")},
    )
    assert bad_resp.status_code == 202
    bad_job_id = bad_resp.json()["id"]
    bad_result = client.get(f"/api/v1/analysis/{bad_job_id}").json()
    assert bad_result["status"] == "failed"
    assert bad_result["overall_score"] is None
    assert bad_result["breakdown"] == []
    assert bad_result["error"]

    # Authorization: another user cannot read demo user's job
    reg = client.post(
        "/api/v1/auth/register",
        json={"name": "Other User", "email": "other@example.com", "password": "password123"},
    )
    assert reg.status_code == 201
    other_token = reg.json()["token"]
    cross_user = client.get(
        f"/api/v1/analysis/{bad_job_id}",
        headers={"Authorization": f"Bearer {other_token}"},
    )
    assert cross_user.status_code == 404

    # Missing core dependency raises explicit FeatureExtractionUnavailableError (no silent fallback)
    video_path = _create_opencv_test_video(tmp_path / "dep_fail.avi", duration_s=5)
    extractor = M1FeatureExtractor(test_settings)
    m1, _, _ = extractor._ensure_initialized()
    orig_extract = m1["metadata_extractor"].MetadataExtractor.extract

    def _missing_dep(self_ext: Any, path: Path) -> list[Any]:
        raise m1["foundation"].DependencyNotAvailableError(
            "cv2 missing",
            context={"package": "cv2"},
        )

    m1["metadata_extractor"].MetadataExtractor.extract = _missing_dep
    try:
        with pytest.raises(FeatureExtractionUnavailableError):
            extractor.extract_video_features(str(video_path), title="Dep test", niche="Tech")
    finally:
        m1["metadata_extractor"].MetadataExtractor.extract = orig_extract

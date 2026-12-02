from __future__ import annotations

import shutil
import subprocess
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.db.session import reset_runtime
from app.main import create_app


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Isolated per-test settings backed by a temporary SQLite DB and uploads folder."""
    db_file = tmp_path / "test.db"
    return Settings(
        app_env="test",
        database_url=f"sqlite:///{db_file.as_posix()}",
        db_fallback_to_sqlite=False,
        redis_url="",
        data_dir=tmp_path / "data",
        model_dir=tmp_path / "models",
        sqlite_fallback_path=db_file,
        secret_key="test-secret-key-at-least-32-bytes-long",
        youtube_api_key="",
        news_api_key="",
        rss_feed_urls="",
    )


@pytest.fixture
def app_instance(test_settings: Settings) -> Generator[FastAPI, None, None]:
    """Create a FastAPI app configured for tests."""
    reset_runtime()
    app = create_app(test_settings)
    yield app
    reset_runtime()


@pytest.fixture
def client(app_instance: FastAPI) -> Generator[TestClient, None, None]:
    """Yield a TestClient with lifespan startup/shutdown executed."""
    with TestClient(app_instance) as test_client:
        yield test_client


def create_test_video(dest: Path, *, duration_s: int = 30) -> Path | None:
    """Generate a real MP4 video with audio using ffmpeg if available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration_s}:size=320x180:rate=10",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_s}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(dest),
        ],
        capture_output=True,
        timeout=30,
        check=False,
    )
    return dest if proc.returncode == 0 and dest.exists() else None

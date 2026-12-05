from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.core.errors import BadRequestError
from app.services.clip_renderer import probe_video, render_clip
from tests.conftest import create_test_video


@pytest.mark.parametrize("with_audio", [True, False])
def test_rendered_clip_is_vertical_valid_and_preserves_audio_mode(
    tmp_path: Path, with_audio: bool
) -> None:
    if with_audio:
        source = create_test_video(tmp_path / "source.mp4", duration_s=32)
        if source is None:
            pytest.skip("FFmpeg is not installed")
    else:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            pytest.skip("FFmpeg is not installed")
        source = tmp_path / "silent.mp4"
        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=32:size=320x180:rate=10",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(source),
            ],
            capture_output=True,
            check=False,
            timeout=60,
        )
        if result.returncode:
            pytest.skip("The installed FFmpeg lacks the test video encoder")

    output = tmp_path / "clips" / "vertical.mp4"
    duration = render_clip(source, output, start_s=3.25, end_s=28.25, source_duration_s=32.0)
    assert duration == pytest.approx(25.0, abs=0.5)
    info = probe_video(output)
    video = next(stream for stream in info["streams"] if stream["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    assert any(stream["codec_type"] == "audio" for stream in info["streams"]) is with_audio


def test_clip_timestamps_outside_source_are_rejected(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is not installed")
    source = create_test_video(tmp_path / "source.mp4", duration_s=30)
    if source is None:
        pytest.skip("FFmpeg cannot create the test source")
    with pytest.raises(BadRequestError, match="invalid timestamps"):
        render_clip(source, tmp_path / "bad.mp4", start_s=10, end_s=32, source_duration_s=30)


def test_transcript_captions_are_burned_at_clip_relative_timestamps(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is not installed")
    source = tmp_path / "black.mp4"
    created = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=10:d=12",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert created.returncode == 0, created.stderr.decode(errors="replace")

    output = tmp_path / "captioned.mp4"
    render_clip(
        source,
        output,
        start_s=4,
        end_s=8,
        source_duration_s=12,
        transcript_segments=[{"start_seconds": 6, "end_seconds": 7, "text": "SYNC CAPTION"}],
        caption_font_size=36,
    )
    assert probe_video(output)["duration_seconds"] == pytest.approx(4, abs=0.5)

    def bright_caption_pixels(at_seconds: float) -> int:
        frame = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                str(at_seconds),
                "-i",
                str(output),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ],
            capture_output=True,
            check=True,
            timeout=30,
        )
        pixels = np.asarray(Image.open(io.BytesIO(frame.stdout)).convert("RGB"))
        lower = pixels[int(pixels.shape[0] * 0.7) :, :, :]
        return int(np.count_nonzero(lower.min(axis=2) > 200))

    assert bright_caption_pixels(2.5) > 100
    assert bright_caption_pixels(0.5) < 100
    assert bright_caption_pixels(3.5) < 100

"""Phase 2A unit and synthetic-fixture tests for video processing and Whisper transcription.

Tests use small, locally generated synthetic media fixtures and test-only
runtime stubs when optional binaries (OpenCV, FFmpeg, faster-whisper) are not
installed. Conditional real-runtime integration tests are marked to skip
automatically when the corresponding optional library or local model is absent.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import shutil
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from audio.transcription import AudioTranscriber, extract_audio_from_video
from foundation import (
    AIEngineSettings,
    DependencyNotAvailableError,
    MediaInputError,
    ModelLoadError,
)
from fusion.feature_builder import FeatureBuilder
from model_adapters.whisper_adapter import WhisperAdapter
from video.frame_extractor import FrameExtractor
from video.metadata_extractor import MetadataExtractor
from video.scene_detector import SceneDetector


def _write_synthetic_wav(path: Path, *, sample_rate: int = 16000, num_frames: int = 1600) -> Path:
    """Create a small local PCM WAV synthetic fixture."""
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * num_frames)
    return path


def _make_synthetic_cv2(
    *,
    frames: list[np.ndarray] | None = None,
    fps: float = 4.0,
    opened: bool = True,
    fourcc: int = 0,
    imwrite_ok: bool = True,
) -> types.SimpleNamespace:
    """Build a lightweight OpenCV-compatible stub backed by real numpy frames."""
    frame_list = (
        frames
        if frames is not None
        else [
            np.zeros((24, 32, 3), dtype=np.uint8)
            if idx < 6
            else np.full((24, 32, 3), 255, dtype=np.uint8)
            for idx in range(12)
        ]
    )

    class _FakeVideoCapture:
        def __init__(self, _path: str) -> None:
            self._idx = 0
            self._released = False

        def isOpened(self) -> bool:  # noqa: N802
            return opened

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self._idx >= len(frame_list):
                return False, None
            frame = frame_list[self._idx]
            self._idx += 1
            return True, frame

        def get(self, prop_id: int) -> float:
            if prop_id == 5:  # CAP_PROP_FPS
                return fps
            if prop_id == 7:  # CAP_PROP_FRAME_COUNT
                return float(len(frame_list))
            if prop_id == 3:  # CAP_PROP_FRAME_WIDTH
                return float(frame_list[0].shape[1]) if frame_list else 0.0
            if prop_id == 4:  # CAP_PROP_FRAME_HEIGHT
                return float(frame_list[0].shape[0]) if frame_list else 0.0
            if prop_id == 6:  # CAP_PROP_FOURCC
                return float(fourcc)
            if prop_id == 0:  # CAP_PROP_POS_MSEC
                return (max(0, self._idx - 1) / fps) * 1000.0 if fps > 0 else 0.0
            return 0.0

        def release(self) -> None:
            self._released = True

    def _cvt_color(img: np.ndarray, _code: int) -> np.ndarray:
        return img.mean(axis=2).astype(np.uint8)

    def _resize(img: np.ndarray, size: tuple[int, int], **_kwargs: Any) -> np.ndarray:
        width, height = size
        y_idx = np.linspace(0, img.shape[0] - 1, height).astype(int)
        x_idx = np.linspace(0, img.shape[1] - 1, width).astype(int)
        return img[np.ix_(y_idx, x_idx)]

    def _imwrite(out_path: str, _img: np.ndarray) -> bool:
        if not imwrite_ok:
            return False
        Path(out_path).write_bytes(b"synthetic-frame-bytes")
        return True

    return types.SimpleNamespace(
        VideoCapture=_FakeVideoCapture,
        CAP_PROP_POS_MSEC=0,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        CAP_PROP_FOURCC=6,
        CAP_PROP_FRAME_COUNT=7,
        COLOR_BGR2GRAY=6,
        INTER_AREA=3,
        cvtColor=_cvt_color,
        resize=_resize,
        imwrite=_imwrite,
    )


def test_video_extractors_validate_paths_and_parameters(tmp_path: Path) -> None:
    settings = AIEngineSettings()
    missing_video = tmp_path / "missing.mp4"
    empty_video = tmp_path / "empty.mp4"
    empty_video.write_bytes(b"")

    for extractor_call in (
        lambda p: FrameExtractor(settings).extract(p),
        lambda p: SceneDetector(settings).detect(p),
        lambda p: MetadataExtractor(settings).extract(p),
    ):
        with pytest.raises(MediaInputError):
            extractor_call(missing_video)
        with pytest.raises(MediaInputError):
            extractor_call(tmp_path)
        with pytest.raises(MediaInputError):
            extractor_call(empty_video)

    valid_stub_file = tmp_path / "sample.mp4"
    valid_stub_file.write_bytes(b"not-empty")

    with pytest.raises(MediaInputError):
        FrameExtractor(settings).extract(valid_stub_file, sample_fps=0.0)
    with pytest.raises(MediaInputError):
        SceneDetector(settings).detect(valid_stub_file, threshold=0.0)
    with pytest.raises(MediaInputError):
        SceneDetector(settings).detect(valid_stub_file, threshold=1.5)


def test_frame_extractor_sampling_timestamps_and_output_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video_file = tmp_path / "synthetic.mp4"
    video_file.write_bytes(b"synthetic-video-fixture")
    out_dir = tmp_path / "frames"

    fake_cv2 = _make_synthetic_cv2(fps=4.0)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    records = FrameExtractor(AIEngineSettings()).extract(
        video_file,
        sample_fps=2.0,
        output_dir=out_dir,
    )

    # 12 frames at 4.0 fps (0.0s .. 2.75s) sampled at 2.0 fps -> every 0.5s (6 samples)
    assert len(records) == 6
    timestamps = [rec.value["timestamp_seconds"] for rec in records if isinstance(rec.value, dict)]
    assert timestamps == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    for rec in records:
        assert isinstance(rec.value, dict)
        assert rec.value["width"] == 32
        assert rec.value["height"] == 24
        assert Path(rec.value["output_path"]).is_file()
        assert rec.provenance.module == "video.frame_extractor"


def test_frame_extractor_corrupt_video_raises_media_input_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video_file = tmp_path / "corrupt.mp4"
    video_file.write_bytes(b"corrupt")

    monkeypatch.setitem(sys.modules, "cv2", _make_synthetic_cv2(opened=False))
    with pytest.raises(MediaInputError):
        FrameExtractor(AIEngineSettings()).extract(video_file)

    monkeypatch.setitem(sys.modules, "cv2", _make_synthetic_cv2(frames=[], fps=4.0))
    with pytest.raises(MediaInputError):
        FrameExtractor(AIEngineSettings()).extract(video_file)


def test_scene_detector_detects_real_transition_and_handles_static_video(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video_file = tmp_path / "scene_test.mp4"
    video_file.write_bytes(b"synthetic-video-fixture")

    # Transition from black (frames 0..5) to white (frames 6..11) at t = 1.5s
    monkeypatch.setitem(sys.modules, "cv2", _make_synthetic_cv2(fps=4.0))
    scenes = SceneDetector(AIEngineSettings()).detect(video_file, threshold=0.5)
    assert len(scenes) == 1
    scene_val = scenes[0].value
    assert isinstance(scene_val, dict)
    assert scene_val["frame_index"] == 6
    assert scene_val["timestamp_seconds"] == 1.5
    assert scene_val["diff_score"] == 1.0
    assert scenes[0].provenance.module == "video.scene_detector"

    # Static video must return zero scenes (no fabricated transitions)
    static_frames = [np.full((24, 32, 3), 128, dtype=np.uint8) for _ in range(8)]
    monkeypatch.setitem(sys.modules, "cv2", _make_synthetic_cv2(frames=static_frames, fps=4.0))
    assert SceneDetector(AIEngineSettings()).detect(video_file, threshold=0.3) == []


def test_metadata_extractor_explicitly_reports_missing_fields_and_merges_ffprobe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video_file = tmp_path / "meta.mp4"
    video_file.write_bytes(b"synthetic-video-fixture")

    # Without ffprobe and without FOURCC, missing fields are reported explicitly
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setitem(sys.modules, "cv2", _make_synthetic_cv2(fps=4.0, fourcc=0))
    records = MetadataExtractor(AIEngineSettings()).extract(video_file)
    by_name = {rec.name: rec.value for rec in records}

    assert by_name["fps"] == 4.0
    assert by_name["frame_count"] == 12
    assert by_name["duration_seconds"] == 3.0
    assert by_name["width"] == 32
    assert by_name["height"] == 24
    assert by_name["resolution"] == "32x24"
    assert "codec" not in by_name
    assert "has_audio" not in by_name
    summary = by_name["video_metadata_summary"]
    assert isinstance(summary, dict)
    assert set(summary["missing_fields"]) == {"codec", "has_audio"}

    # With ffprobe returning container codec and audio presence
    monkeypatch.setattr(shutil, "which", lambda name: "ffprobe" if name == "ffprobe" else None)
    ffprobe_payload = {
        "format": {"duration": "3.0"},
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 32,
                "height": 24,
                "avg_frame_rate": "4/1",
                "nb_frames": "12",
            },
            {"codec_type": "audio", "codec_name": "aac"},
        ],
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=["ffprobe"],
            returncode=0,
            stdout=json.dumps(ffprobe_payload),
            stderr="",
        ),
    )
    enriched = {
        rec.name: rec.value for rec in MetadataExtractor(AIEngineSettings()).extract(video_file)
    }
    assert enriched["codec"] == "h264"
    assert enriched["has_audio"] is True
    enriched_summary = enriched["video_metadata_summary"]
    assert isinstance(enriched_summary, dict)
    assert enriched_summary["missing_fields"] == []


def test_whisper_adapter_lazy_loading_missing_model_and_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    whisper_dir = model_dir / "whisper" / "base"
    whisper_dir.mkdir(parents=True)

    settings = AIEngineSettings(model_dir=model_dir, device="cpu")
    adapter = WhisperAdapter(settings)
    assert adapter.is_loaded is False
    assert adapter.spec.backend == "faster-whisper"
    assert adapter.spec.device == "cpu"

    # Missing faster_whisper package -> DependencyNotAvailableError
    monkeypatch.delitem(sys.modules, "faster_whisper", raising=False)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "faster_whisper" else real_find_spec(name),
    )
    import builtins

    real_import = builtins.__import__

    def _block_fw(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "faster_whisper":
            raise ImportError("No module named 'faster_whisper'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_fw)
    with pytest.raises(DependencyNotAvailableError):
        adapter.load()

    # Restore import and provide a fake faster_whisper while model.bin is still missing
    monkeypatch.setattr(builtins, "__import__", real_import)
    captured_init: dict[str, Any] = {}

    class _FakeWhisperModel:
        def __init__(self, model_source: str, **kwargs: Any) -> None:
            captured_init["model_source"] = model_source
            captured_init["kwargs"] = kwargs

        def transcribe(
            self, _audio_path: str, language: str | None = None
        ) -> tuple[list[Any], Any]:
            seg1 = types.SimpleNamespace(start=0.0, end=1.25, text=" Hello creators ")
            seg2 = types.SimpleNamespace(start=1.3, end=2.6, text="Welcome back.")
            info = types.SimpleNamespace(language=language or "en", duration=2.6)
            return [seg1, seg2], info

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=_FakeWhisperModel),
    )

    with pytest.raises(ModelLoadError):
        adapter.load()

    # Adding local model.bin allows offline CPU loading without network download
    (whisper_dir / "model.bin").write_bytes(b"dummy-ct2-weights-marker")
    audio_file = _write_synthetic_wav(tmp_path / "speech.wav")

    records = AudioTranscriber(settings).transcribe(audio_file, adapter=adapter, language="en")
    assert adapter.is_loaded is True
    assert captured_init["model_source"] == str(whisper_dir)
    assert captured_init["kwargs"]["device"] == "cpu"
    assert captured_init["kwargs"]["compute_type"] == "int8"
    assert captured_init["kwargs"]["local_files_only"] is True
    assert len(records) == 2
    assert records[0].value == {
        "segment_index": 0,
        "start_seconds": 0.0,
        "end_seconds": 1.25,
        "text": "Hello creators",
        "language": "en",
    }
    assert records[1].value["start_seconds"] == 1.3
    assert records[1].value["end_seconds"] == 2.6
    assert records[1].provenance.model_id == "base"
    assert records[1].provenance.model_version == "faster-whisper"


def test_audio_transcription_rejects_empty_and_invalid_audio(tmp_path: Path) -> None:
    transcriber = AudioTranscriber(AIEngineSettings())

    with pytest.raises(MediaInputError):
        transcriber.transcribe(tmp_path / "missing.wav")

    zero_byte = tmp_path / "zero.wav"
    zero_byte.write_bytes(b"")
    with pytest.raises(MediaInputError):
        transcriber.transcribe(zero_byte)

    empty_frames_wav = _write_synthetic_wav(tmp_path / "empty_frames.wav", num_frames=0)
    with pytest.raises(MediaInputError):
        transcriber.transcribe(empty_frames_wav)

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"not-a-valid-riff-wave-file")
    with pytest.raises(MediaInputError):
        transcriber.transcribe(corrupt_wav)


def test_feature_builder_process_video_orchestration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"synthetic-video-fixture")
    audio_file = _write_synthetic_wav(tmp_path / "clip.wav")

    model_dir = tmp_path / "models"
    whisper_dir = model_dir / "whisper" / "base"
    whisper_dir.mkdir(parents=True)
    (whisper_dir / "model.bin").write_bytes(b"dummy-ct2-weights-marker")

    class _FakeWhisperModel:
        def __init__(self, _source: str, **_kwargs: Any) -> None:
            pass

        def transcribe(
            self, _audio_path: str, language: str | None = None
        ) -> tuple[list[Any], Any]:
            seg = types.SimpleNamespace(start=0.2, end=1.8, text="First test segment")
            return [seg], types.SimpleNamespace(language=language or "en", duration=3.0)

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setitem(sys.modules, "cv2", _make_synthetic_cv2(fps=4.0))
    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=_FakeWhisperModel),
    )

    settings = AIEngineSettings(model_dir=model_dir, device="cpu")
    builder = FeatureBuilder(settings)
    bundle = builder.process_video(
        video_file,
        audio_path=audio_file,
        sample_fps=2.0,
        scene_threshold=0.5,
        language="en",
    )

    assert bundle["schema_version"] == "2a.1"
    assert bundle["media_id"] == "clip"
    assert bundle["metadata"]["resolution"] == "32x24"
    assert len(bundle["frames"]) == 6
    assert len(bundle["scenes"]) == 1
    assert len(bundle["transcript_segments"]) == 1
    assert bundle["transcript_segments"][0]["text"] == "First test segment"
    assert set(bundle["modalities"]) == {"audio", "video"}

    # Missing ffmpeg when no audio_path is supplied raises DependencyNotAvailableError
    with pytest.raises(DependencyNotAvailableError):
        extract_audio_from_video(video_file, tmp_path / "out.wav")

    with pytest.raises(MediaInputError):
        builder.build([], media_id="   ")


@pytest.mark.skipif(
    importlib.util.find_spec("cv2") is None,
    reason="opencv-python-headless ('cv2') is not installed in this environment",
)
def test_real_opencv_synthetic_video_processing(tmp_path: Path) -> None:
    """Conditional real-OpenCV integration test over a generated synthetic AVI clip."""
    cv2: Any = importlib.import_module("cv2")

    video_path = tmp_path / "real_synthetic.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        4.0,
        (64, 48),
    )
    assert writer.isOpened()
    try:
        for idx in range(8):
            frame = (
                np.zeros((48, 64, 3), dtype=np.uint8)
                if idx < 4
                else np.full((48, 64, 3), 255, dtype=np.uint8)
            )
            writer.write(frame)
    finally:
        writer.release()

    settings = AIEngineSettings()
    frames = FrameExtractor(settings).extract(video_path, sample_fps=2.0)
    scenes = SceneDetector(settings).detect(video_path, threshold=0.5)
    meta = {r.name: r.value for r in MetadataExtractor(settings).extract(video_path)}

    assert len(frames) == 4
    assert len(scenes) == 1
    assert meta["width"] == 64
    assert meta["height"] == 48


def _local_whisper_weights_available() -> bool:
    settings = AIEngineSettings()
    whisper_dir = settings.model_dir / "whisper"
    if not whisper_dir.exists():
        return False
    return (whisper_dir / "model.bin").is_file() or (
        whisper_dir / settings.whisper_model_name / "model.bin"
    ).is_file()


@pytest.mark.skipif(
    importlib.util.find_spec("faster_whisper") is None or not _local_whisper_weights_available(),
    reason="faster-whisper or local CTranslate2 model weights are not available",
)
def test_real_faster_whisper_local_inference(tmp_path: Path) -> None:
    """Conditional real-model integration test using locally stored Whisper weights."""
    audio_file = _write_synthetic_wav(tmp_path / "silence.wav", num_frames=16000)
    settings = AIEngineSettings()
    records = AudioTranscriber(settings).transcribe(audio_file, language="en")
    assert isinstance(records, list)

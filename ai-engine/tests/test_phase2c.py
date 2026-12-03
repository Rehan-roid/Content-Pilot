"""Phase 2C tests for Visual Intelligence (CLIP, OpenCV visual stats, YuNet, PaddleOCR, fusion).

Tests validate real Pillow/NumPy/OpenCV behaviors, lazy loading, offline
no-auto-download safeguards, IoU face tracking, empty/corrupt frame handling,
and visual fusion without network access. Genuine pretrained model tests are
explicitly separated and marked to skip unless local weights and optional
dependencies are installed.
"""

from __future__ import annotations

import builtins
import contextlib
import importlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from foundation import (
    AIEngineSettings,
    DependencyNotAvailableError,
    FeatureExtractionError,
    MediaInputError,
    ModelLoadError,
)
from fusion.feature_builder import FeatureBuilder
from model_adapters.clip_adapter import CLIPAdapter
from vision.face_tracking import FaceTracker
from vision.image_embeddings import ImageEmbeddingExtractor
from vision.ocr import OCRExtractor
from vision.visual_features import VisualFeatureExtractor


def _write_png(path: Path, array: np.ndarray) -> Path:
    img = Image.fromarray(array.astype(np.uint8), mode="RGB")
    img.save(path)
    return path


def _make_fake_transformers_and_torch(
    dim: int = 512,
) -> tuple[types.SimpleNamespace, types.SimpleNamespace, dict[str, Any]]:
    state: dict[str, Any] = {"loaded": 0, "eval_called": False, "last_batch": 0}

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to(self, _device: str) -> _FakeTensor:
            return self

        def norm(self, **_kwargs: Any) -> _FakeTensor:
            norms = np.linalg.norm(self._arr, axis=-1, keepdims=True)
            return _FakeTensor(norms)

        def clamp(self, min: float = 1e-12) -> _FakeTensor:  # noqa: A002
            return _FakeTensor(np.maximum(self._arr, min))

        def __truediv__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self._arr / other._arr)

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def tolist(self) -> list[list[float]]:
            return self._arr.tolist()

    class _FakeCLIPModel:
        def to(self, _device: str) -> _FakeCLIPModel:
            return self

        def eval(self) -> None:
            state["eval_called"] = True

        def get_image_features(self, **inputs: Any) -> _FakeTensor:
            batch_n = int(inputs["batch_size"])
            state["last_batch"] = batch_n
            arr = np.tile(np.linspace(1.0, 2.0, dim, dtype=np.float32), (batch_n, 1))
            return _FakeTensor(arr)

    class _FakeCLIPProcessor:
        def __call__(self, *, images: list[Any], return_tensors: str) -> dict[str, Any]:
            assert return_tensors == "pt"
            return {"batch_size": len(images)}

    def _from_pretrained_model(source: str, **kwargs: Any) -> _FakeCLIPModel:
        state["loaded"] += 1
        state["model_source"] = source
        state["local_files_only"] = kwargs.get("local_files_only")
        return _FakeCLIPModel()

    def _from_pretrained_proc(source: str, **kwargs: Any) -> _FakeCLIPProcessor:
        state["proc_source"] = source
        state["proc_local_only"] = kwargs.get("local_files_only")
        return _FakeCLIPProcessor()

    fake_torch = types.SimpleNamespace(
        Tensor=_FakeTensor,
        no_grad=lambda: contextlib.nullcontext(),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    fake_transformers = types.SimpleNamespace(
        __version__="4.49.0-stub",
        CLIPModel=types.SimpleNamespace(from_pretrained=_from_pretrained_model),
        CLIPProcessor=types.SimpleNamespace(from_pretrained=_from_pretrained_proc),
    )
    return fake_torch, fake_transformers, state


def _make_vision_cv2_stub(
    *,
    detections_per_call: list[np.ndarray | None] | None = None,
) -> tuple[types.SimpleNamespace, dict[str, Any]]:
    state: dict[str, Any] = {"detect_calls": 0, "input_sizes": [], "capture_reads": 0}
    det_list = list(detections_per_call or [])

    class _FakeDetector:
        def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802
            state["input_sizes"].append(size)

        def detect(self, _image: np.ndarray) -> tuple[bool, np.ndarray | None]:
            idx = state["detect_calls"]
            state["detect_calls"] += 1
            if idx < len(det_list):
                faces = det_list[idx]
                return (faces is not None), faces
            return False, None

    def _imread(path_str: str) -> np.ndarray | None:
        p = Path(path_str)
        if not p.is_file() or p.read_bytes() == b"corrupt":
            return None
        with Image.open(p) as img:
            return np.asarray(img.convert("RGB"))[:, :, ::-1].copy()

    def _cvt_color(img: np.ndarray, code: int) -> np.ndarray:
        if code == 40:  # COLOR_BGR2HSV
            rgb = img[:, :, ::-1]
            return np.asarray(Image.fromarray(rgb, mode="RGB").convert("HSV"), dtype=np.uint8)
        return img.mean(axis=2).astype(np.uint8)

    def _laplacian(gray: np.ndarray, _dtype: int) -> np.ndarray:
        return np.diff(gray.astype(np.float64), axis=1, prepend=gray[:, :1])

    def _canny(gray: np.ndarray, _t1: int, _t2: int) -> np.ndarray:
        grad = np.abs(np.diff(gray.astype(np.float32), axis=1, prepend=gray[:, :1]))
        return ((grad > 10.0).astype(np.uint8)) * 255

    # Minimal VideoCapture + imwrite support for FeatureBuilder.process_video() tests
    frame_a = np.full((32, 48, 3), 20, dtype=np.uint8)
    frame_b = np.full((32, 48, 3), 220, dtype=np.uint8)
    video_frames = [frame_a, frame_a, frame_b, frame_b]

    class _FakeCap:
        def __init__(self, _p: str) -> None:
            self._idx = 0

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self._idx >= len(video_frames):
                return False, None
            f = video_frames[self._idx]
            self._idx += 1
            state["capture_reads"] += 1
            return True, f

        def get(self, prop_id: int) -> float:
            if prop_id == 5:
                return 2.0
            if prop_id == 7:
                return float(len(video_frames))
            if prop_id == 3:
                return 48.0
            if prop_id == 4:
                return 32.0
            return 0.0

        def release(self) -> None:
            return None

    def _imwrite(out_path: str, img: np.ndarray) -> bool:
        Image.fromarray(img[:, :, ::-1], mode="RGB").save(out_path)
        return True

    def _resize(img: np.ndarray, size: tuple[int, int], **_kwargs: Any) -> np.ndarray:
        w, h = size
        yi = np.linspace(0, img.shape[0] - 1, h).astype(int)
        xi = np.linspace(0, img.shape[1] - 1, w).astype(int)
        return img[np.ix_(yi, xi)]

    fake_cv2 = types.SimpleNamespace(
        __version__="4.10.0-stub",
        COLOR_BGR2GRAY=6,
        COLOR_BGR2HSV=40,
        CV_64F=6,
        INTER_AREA=3,
        CAP_PROP_POS_MSEC=0,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        CAP_PROP_FOURCC=6,
        CAP_PROP_FRAME_COUNT=7,
        imread=_imread,
        imwrite=_imwrite,
        resize=_resize,
        cvtColor=_cvt_color,
        Laplacian=_laplacian,
        Canny=_canny,
        VideoCapture=_FakeCap,
        FaceDetectorYN=types.SimpleNamespace(create=lambda **_kw: _FakeDetector()),
    )
    return fake_cv2, state


def test_clip_adapter_and_image_embeddings_lazy_offline_and_timestamps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    clip_dir = model_dir / "clip" / "clip-vit-base-patch32"
    clip_dir.mkdir(parents=True)

    settings = AIEngineSettings(model_dir=model_dir, device="cpu")
    adapter = CLIPAdapter(settings)
    assert adapter.is_loaded is False
    assert adapter.spec.model_name == "openai/clip-vit-base-patch32"
    assert adapter.spec.backend == "transformers-clip"

    # Empty image list returns [] without loading model
    assert ImageEmbeddingExtractor(settings).extract([], adapter=adapter) == []
    assert adapter.is_loaded is False

    # Missing transformers -> DependencyNotAvailableError when weights exist
    (clip_dir / "config.json").write_text("{}", encoding="utf-8")
    (clip_dir / "model.safetensors").write_bytes(b"weights")
    real_import = builtins.__import__

    def _block_transformers(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "transformers":
            raise ImportError("No module named 'transformers'")
        return real_import(name, *args, **kwargs)

    fake_torch, fake_transformers, state = _make_fake_transformers_and_torch(dim=512)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(builtins, "__import__", _block_transformers)
    with pytest.raises(DependencyNotAvailableError):
        adapter.load()
    monkeypatch.setattr(builtins, "__import__", real_import)

    # Missing weights in offline mode -> ModelLoadError
    empty_clip_dir = tmp_path / "empty_models"
    empty_adapter = CLIPAdapter(AIEngineSettings(model_dir=empty_clip_dir))
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    with pytest.raises(ModelLoadError):
        empty_adapter.load()

    # Valid local directory loads lazily and preserves timestamps & metadata
    img1 = _write_png(tmp_path / "f1.png", np.full((16, 16, 3), 40, dtype=np.uint8))
    img2 = _write_png(tmp_path / "f2.png", np.full((16, 16, 3), 200, dtype=np.uint8))

    records = ImageEmbeddingExtractor(settings).extract(
        [img1, img2],
        adapter=adapter,
        timestamps_seconds=[0.0, 0.5],
        batch_size=1,
    )
    assert adapter.is_loaded is True
    assert state["model_source"] == str(clip_dir)
    assert state["local_files_only"] is True
    assert len(records) == 2
    assert isinstance(records[0].value, dict)
    assert records[0].value["embedding_dim"] == 512
    assert records[0].value["timestamp_seconds"] == 0.0
    assert records[1].value["timestamp_seconds"] == 0.5
    assert records[0].provenance.model_id == "openai/clip-vit-base-patch32"

    # Mismatched timestamps rejected
    with pytest.raises(MediaInputError):
        ImageEmbeddingExtractor(settings).extract([img1, img2], timestamps_seconds=[0.0])


def test_visual_features_extracts_measurable_stats_and_rejects_corrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_cv2, _ = _make_vision_cv2_stub()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    dark = _write_png(tmp_path / "dark.png", np.full((20, 30, 3), 10, dtype=np.uint8))
    bright_sharp = np.zeros((20, 30, 3), dtype=np.uint8)
    bright_sharp[:, 15:, :] = 250
    bright = _write_png(tmp_path / "bright.png", bright_sharp)

    records = VisualFeatureExtractor(AIEngineSettings()).extract(
        [dark, bright],
        timestamps_seconds=[0.0, 1.0],
    )
    assert len(records) == 3
    f0 = records[0].value
    f1 = records[1].value
    summary = records[2].value
    assert isinstance(f0, dict) and isinstance(f1, dict) and isinstance(summary, dict)
    assert f0["brightness_mean"] < f1["brightness_mean"]
    assert f1["contrast_rms"] > f0["contrast_rms"]
    assert f1["sharpness_laplacian_var"] > f0["sharpness_laplacian_var"]
    assert f0["timestamp_seconds"] == 0.0
    assert summary["frame_count"] == 2

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"corrupt")
    with pytest.raises(MediaInputError):
        VisualFeatureExtractor(AIEngineSettings()).extract([corrupt])


def test_face_tracker_yunet_iou_tracking_and_empty_frames(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    yunet_dir = model_dir / "yunet"
    yunet_dir.mkdir(parents=True)
    settings = AIEngineSettings(model_dir=model_dir)

    img1 = _write_png(tmp_path / "f1.png", np.zeros((100, 100, 3), dtype=np.uint8))
    img2 = _write_png(tmp_path / "f2.png", np.zeros((100, 100, 3), dtype=np.uint8))
    img3 = _write_png(tmp_path / "f3.png", np.zeros((100, 100, 3), dtype=np.uint8))

    # Missing YuNet ONNX file -> ModelLoadError (no auto-download)
    fake_cv2, _ = _make_vision_cv2_stub()
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    with pytest.raises(ModelLoadError):
        FaceTracker(settings).track([img1])

    # Place local YuNet ONNX marker; frame1 has 1 face, frame2 overlapping same face, frame3 none
    (yunet_dir / "face_detection_yunet_2023mar.onnx").write_bytes(b"dummy-onnx")
    det_f1 = np.array([[10, 10, 30, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.92]], dtype=np.float32)
    det_f2 = np.array([[12, 12, 30, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.89]], dtype=np.float32)
    fake_cv2, state = _make_vision_cv2_stub(detections_per_call=[det_f1, det_f2, None])
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    tracker = FaceTracker(settings)
    assert tracker.is_loaded is False
    records = tracker.track([img1, img2, img3], timestamps_seconds=[0.0, 0.5, 1.0])
    assert tracker.is_loaded is True
    assert len(state["input_sizes"]) == 3

    face_records = [r for r in records if r.name == "face_detection"]
    summary = [r for r in records if r.name == "face_tracking_summary"][0].value
    assert len(face_records) == 2
    assert isinstance(face_records[0].value, dict) and isinstance(face_records[1].value, dict)
    assert face_records[0].value["track_id"] == face_records[1].value["track_id"] == "track_0"
    assert face_records[0].confidence == pytest.approx(0.92, rel=1e-4)
    assert isinstance(summary, dict)
    assert summary["frames_with_faces"] == 2
    assert summary["unique_temporary_tracks"] == 1


def test_ocr_extractor_paddleocr_ppocrv5_empty_and_failure_handling(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    det_dir = model_dir / "paddleocr" / "det"
    rec_dir = model_dir / "paddleocr" / "rec"
    det_dir.mkdir(parents=True)
    rec_dir.mkdir(parents=True)

    settings = AIEngineSettings(model_dir=model_dir)
    img1 = _write_png(tmp_path / "ocr1.png", np.zeros((32, 64, 3), dtype=np.uint8))
    img2 = _write_png(tmp_path / "ocr2.png", np.zeros((32, 64, 3), dtype=np.uint8))

    paddle_mod = types.SimpleNamespace(__version__="3.0.0-stub")
    ocr_calls: dict[str, Any] = {"init_kwargs": None, "predict_paths": []}

    class _FakePaddleOCR:
        def __init__(self, **kwargs: Any) -> None:
            ocr_calls["init_kwargs"] = kwargs

        def predict(self, img_path: str) -> list[dict[str, Any]]:
            ocr_calls["predict_paths"].append(img_path)
            if img_path.endswith("ocr2.png"):
                return [{"rec_texts": [], "rec_scores": [], "dt_polys": []}]
            return [
                {
                    "rec_texts": ["SUBSCRIBE NOW", "  "],
                    "rec_scores": [0.97, 0.1],
                    "dt_polys": [[[1, 2], [20, 2], [20, 12], [1, 12]], []],
                }
            ]

    paddleocr_mod = types.SimpleNamespace(__version__="3.0.0-stub", PaddleOCR=_FakePaddleOCR)
    monkeypatch.setitem(sys.modules, "paddle", paddle_mod)
    monkeypatch.setitem(sys.modules, "paddleocr", paddleocr_mod)

    # Empty local det/rec directories in offline mode -> ModelLoadError
    with pytest.raises(ModelLoadError):
        OCRExtractor(settings).extract([img1])

    # Populate local model directories -> extracts text cleanly, handles empty frame
    (det_dir / "inference.pdmodel").write_bytes(b"det")
    (rec_dir / "inference.pdmodel").write_bytes(b"rec")

    extractor = OCRExtractor(settings)
    records = extractor.extract([img1, img2], timestamps_seconds=[0.0, 1.0])
    assert ocr_calls["init_kwargs"]["ocr_version"] == "PP-OCRv5"
    assert ocr_calls["init_kwargs"]["lang"] == "en"
    assert len(records) == 1
    assert isinstance(records[0].value, dict)
    assert records[0].value["text"] == "SUBSCRIBE NOW"
    assert records[0].value["timestamp_seconds"] == 0.0
    assert records[0].confidence == 0.97

    # Runtime predict error raises FeatureExtractionError rather than fabricating text
    def _boom(_img: str) -> Any:
        raise RuntimeError("inference crash")

    extractor._ocr_pipeline.predict = _boom
    with pytest.raises(FeatureExtractionError):
        extractor.extract([img1])


def test_visual_fusion_avoids_duplicate_frame_extraction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video_file = tmp_path / "video.mp4"
    video_file.write_bytes(b"synthetic-video")
    with wave_open_helper(tmp_path / "audio.wav") as audio_file:
        pass

    model_dir = tmp_path / "models"
    clip_dir = model_dir / "clip"
    yunet_dir = model_dir / "yunet"
    det_dir = model_dir / "paddleocr" / "det"
    rec_dir = model_dir / "paddleocr" / "rec"
    for d in (clip_dir, yunet_dir, det_dir, rec_dir):
        d.mkdir(parents=True)
    (clip_dir / "config.json").write_text("{}", encoding="utf-8")
    (clip_dir / "model.safetensors").write_bytes(b"clip")
    (yunet_dir / "face_detection_yunet_2023mar.onnx").write_bytes(b"yunet")
    (det_dir / "inference.pdmodel").write_bytes(b"det")
    (rec_dir / "inference.pdmodel").write_bytes(b"rec")

    fake_cv2, cv2_state = _make_vision_cv2_stub()
    fake_torch, fake_transformers, _ = _make_fake_transformers_and_torch(dim=512)

    class _FakeWhisper:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def transcribe(self, _p: str, language: str | None = None) -> tuple[list[Any], Any]:
            return [], types.SimpleNamespace(language=language or "en", duration=2.0)

    whisper_dir = model_dir / "whisper" / "base"
    whisper_dir.mkdir(parents=True)
    (whisper_dir / "model.bin").write_bytes(b"whisper")

    class _FakePaddleOCR:
        def __init__(self, **_kw: Any) -> None:
            pass

        def predict(self, _img: str) -> list[dict[str, Any]]:
            return [{"rec_texts": ["ON SCREEN"], "rec_scores": [0.95], "dt_polys": []}]

    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_FakeWhisper)
    )
    monkeypatch.setitem(sys.modules, "paddle", types.SimpleNamespace(__version__="3.0.0-stub"))
    monkeypatch.setitem(
        sys.modules,
        "paddleocr",
        types.SimpleNamespace(__version__="3.0.0-stub", PaddleOCR=_FakePaddleOCR),
    )

    builder = FeatureBuilder(AIEngineSettings(model_dir=model_dir))
    bundle = builder.process_video(
        video_file,
        audio_path=audio_file,
        sample_fps=1.0,
        scene_threshold=0.5,
        include_visual_intelligence=True,
    )

    # VideoCapture reads 4 frames once for FrameExtractor + 4 frames once for SceneDetector = 8
    # (no duplicate FrameExtractor run for visual intelligence).
    assert cv2_state["capture_reads"] == 8
    assert len(bundle["frames"]) == 2
    assert len(bundle["image_embeddings"]) == 2
    assert bundle["visual_features"]["summary"]["frame_count"] == 2
    assert bundle["face_tracking_summary"]["frame_count"] == 2
    assert len(bundle["ocr_texts"]) == 2
    assert bundle["image_embeddings"][0]["timestamp_seconds"] == 0.0
    assert bundle["image_embeddings"][1]["timestamp_seconds"] == 1.0


@contextlib.contextmanager
def wave_open_helper(path: Path) -> Any:
    import wave

    with wave.open(str(path), "wb") as wav_handle:
        wav_handle.setnchannels(1)
        wav_handle.setsampwidth(2)
        wav_handle.setframerate(16000)
        wav_handle.writeframes(b"\x00\x00" * 1600)
    yield path


@pytest.mark.skipif(
    importlib.util.find_spec("cv2") is None,
    reason="opencv-python-headless ('cv2') is not installed in this environment",
)
def test_real_opencv_visual_features(tmp_path: Path) -> None:
    """Conditional real-OpenCV visual statistics test over a synthetic image."""
    img_path = _write_png(tmp_path / "real_vis.png", np.full((32, 32, 3), 120, dtype=np.uint8))
    records = VisualFeatureExtractor(AIEngineSettings()).extract([img_path])
    assert len(records) == 2


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("transformers") is None
    or not (AIEngineSettings().model_dir / "clip" / "config.json").is_file(),
    reason="torch, transformers, or local CLIP weights are unavailable",
)
def test_real_clip_pretrained_inference(tmp_path: Path) -> None:
    """Conditional real pretrained CLIP inference test over a local image."""
    img_path = _write_png(tmp_path / "real_clip.png", np.full((64, 64, 3), 128, dtype=np.uint8))
    records = ImageEmbeddingExtractor(AIEngineSettings()).extract([img_path])
    assert len(records) == 1
    assert isinstance(records[0].value, dict)
    assert records[0].value["embedding_dim"] == 512


@pytest.mark.skipif(
    importlib.util.find_spec("cv2") is None
    or not (AIEngineSettings().model_dir / "yunet" / "face_detection_yunet_2023mar.onnx").is_file(),
    reason="cv2 or local YuNet ONNX weights are unavailable",
)
def test_real_yunet_face_detection(tmp_path: Path) -> None:
    """Conditional real OpenCV YuNet face detection test on a blank image."""
    img_path = _write_png(tmp_path / "blank.png", np.zeros((120, 120, 3), dtype=np.uint8))
    records = FaceTracker(AIEngineSettings()).track([img_path])
    summary = [r for r in records if r.name == "face_tracking_summary"][0].value
    assert isinstance(summary, dict)
    assert summary["total_detections"] == 0


@pytest.mark.skipif(
    importlib.util.find_spec("paddleocr") is None or importlib.util.find_spec("paddle") is None,
    reason="paddleocr and paddlepaddle are not installed in this environment",
)
def test_real_paddleocr_ppocrv5_requires_local_weights_offline(tmp_path: Path) -> None:
    """Conditional real PaddleOCR test verifying offline missing-weight guard."""
    img_path = _write_png(tmp_path / "ocr.png", np.zeros((64, 64, 3), dtype=np.uint8))
    with pytest.raises(ModelLoadError):
        OCRExtractor(AIEngineSettings(model_dir=tmp_path)).extract([img_path])

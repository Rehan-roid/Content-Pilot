"""Focused regression tests for the final M1 integration fixes."""

from __future__ import annotations

import contextlib
import sys
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from audio.vad import VoiceActivityDetector
from foundation import (
    AIEngineSettings,
    FeatureProvenance,
    FeatureRecord,
    MediaInputError,
    ModelLoadError,
)
from fusion.feature_builder import FeatureBuilder
from fusion.timestamp_alignment import TimestampAligner
from text.topic_extraction import TopicExtractor


def _prov(module: str, method: str = "test") -> FeatureProvenance:
    return FeatureProvenance(module=module, method=method)


def test_timestamp_aligner_aligns_point_and_interval_events_preserving_timestamps() -> None:
    aligner = TimestampAligner(AIEngineSettings())
    assert aligner.align([]) == []

    events: list[FeatureRecord | dict[str, Any]] = [
        FeatureRecord(
            name="video_metadata_summary",
            value={"available_fields": ["fps"], "missing_fields": []},
            provenance=_prov("video.metadata_extractor"),
        ),
        FeatureRecord(
            name="video_frame",
            value={"frame_index": 0, "timestamp_seconds": 0.25, "width": 64, "height": 48},
            provenance=_prov("video.frame_extractor"),
        ),
        FeatureRecord(
            name="image_embedding",
            value={
                "frame_index": 1,
                "timestamp_seconds": 1.2,
                "embedding": [0.1, 0.2, 0.3],
                "embedding_dim": 3,
            },
            provenance=_prov("vision.image_embeddings"),
        ),
        FeatureRecord(
            name="transcript_segment",
            value={
                "segment_index": 0,
                "start_seconds": 0.4,
                "end_seconds": 1.6,
                "text": "Hello creators",
            },
            provenance=_prov("audio.transcription"),
        ),
        {
            "module": "audio.vad",
            "name": "speech_segment",
            "start_seconds": 0.5,
            "end_seconds": 0.9,
        },
    ]

    aligned = aligner.align(events, window_seconds=1.0)
    assert len(aligned) == 2

    w0 = aligned[0].value
    w1 = aligned[1].value
    assert isinstance(w0, dict) and isinstance(w1, dict)
    assert w0["window_index"] == 0
    assert w0["window_start_seconds"] == 0.0
    assert w0["window_end_seconds"] == 1.0
    assert w0["modalities"] == ["audio", "video"]

    w0_transcript = [e for e in w0["events"] if e["event_name"] == "transcript_segment"][0]
    assert w0_transcript["start_seconds"] == 0.4
    assert w0_transcript["end_seconds"] == 1.6
    assert w0_transcript["overlap_seconds"] == 0.6

    w1_transcript = [e for e in w1["events"] if e["event_name"] == "transcript_segment"][0]
    assert w1_transcript["start_seconds"] == 0.4
    assert w1_transcript["end_seconds"] == 1.6
    assert w1_transcript["overlap_seconds"] == 0.6

    w1_emb = [e for e in w1["events"] if e["event_name"] == "image_embedding"][0]
    assert w1_emb["timestamp_seconds"] == 1.2
    assert "embedding" not in w1_emb["details"]
    assert w1_emb["details"]["embedding_dim"] == 3

    with pytest.raises(MediaInputError):
        aligner.align(events, window_seconds=0.0)
    with pytest.raises(MediaInputError):
        aligner.align([{"start_seconds": 2.0, "end_seconds": 1.0}])


def test_process_video_strips_ephemeral_paths_but_preserves_explicit_output_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"synthetic-video")
    audio_file = tmp_path / "clip.wav"
    with wave.open(str(audio_file), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)

    model_dir = tmp_path / "models"
    whisper_dir = model_dir / "whisper" / "base"
    whisper_dir.mkdir(parents=True)
    (whisper_dir / "model.bin").write_bytes(b"whisper")

    frame_arr = np.full((24, 32, 3), 128, dtype=np.uint8)

    class _FakeCap:
        def __init__(self, _p: str) -> None:
            self._idx = 0

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self._idx >= 2:
                return False, None
            self._idx += 1
            return True, frame_arr

        def get(self, prop_id: int) -> float:
            return {5: 2.0, 7: 2.0, 3: 32.0, 4: 24.0}.get(prop_id, 0.0)

        def release(self) -> None:
            return None

    def _cvt_color(img: np.ndarray, code: int) -> np.ndarray:
        if code == 40:
            return np.asarray(Image.fromarray(img[:, :, ::-1]).convert("HSV"), dtype=np.uint8)
        return img.mean(axis=2).astype(np.uint8)

    def _imread(path_str: str) -> np.ndarray | None:
        with Image.open(path_str) as img:
            return np.asarray(img.convert("RGB"))[:, :, ::-1].copy()

    def _imwrite(out_path: str, img: np.ndarray) -> bool:
        Image.fromarray(img[:, :, ::-1], mode="RGB").save(out_path)
        return True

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
        VideoCapture=_FakeCap,
        imread=_imread,
        imwrite=_imwrite,
        resize=lambda img, size, **_kw: img[: size[1], : size[0]],
        cvtColor=_cvt_color,
        Laplacian=lambda gray, _d: np.zeros_like(gray, dtype=np.float64),
        Canny=lambda gray, _a, _b: np.zeros_like(gray, dtype=np.uint8),
    )

    class _FakeWhisper:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def transcribe(self, _p: str, language: str | None = None) -> tuple[list[Any], Any]:
            seg = types.SimpleNamespace(start=0.0, end=0.9, text="Hello")
            return [seg], types.SimpleNamespace(language=language or "en", duration=1.0)

    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_FakeWhisper)
    )

    builder = FeatureBuilder(AIEngineSettings(model_dir=model_dir))

    # 1. frame_output_dir=None must NOT leak deleted temporary paths, and aligns when requested
    ephemeral_bundle = builder.process_video(
        video_file,
        audio_path=audio_file,
        sample_fps=2.0,
        include_visual_intelligence=True,
        include_image_embeddings=False,
        include_face_tracking=False,
        include_ocr=False,
        include_timestamp_alignment=True,
        alignment_window_seconds=0.5,
    )
    assert len(ephemeral_bundle["frames"]) == 2
    assert "output_path" not in ephemeral_bundle["frames"][0]
    assert "image_path" not in ephemeral_bundle["visual_features"]["frames"][0]
    assert len(ephemeral_bundle["aligned_windows"]) == 2

    # 2. Explicit frame_output_dir preserves valid on-disk frame paths
    persisted_dir = tmp_path / "saved_frames"
    persisted_bundle = builder.process_video(
        video_file,
        audio_path=audio_file,
        sample_fps=2.0,
        frame_output_dir=persisted_dir,
        include_visual_intelligence=True,
        include_image_embeddings=False,
        include_face_tracking=False,
        include_ocr=False,
    )
    saved_path = Path(persisted_bundle["frames"][0]["output_path"])
    assert saved_path.is_file()
    assert Path(persisted_bundle["visual_features"]["frames"][0]["image_path"]).is_file()


def test_nlp_fusion_prioritizes_spoken_language_preserves_intervals_and_avoids_overwrites(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    ft_dir = model_dir / "fasttext"
    st_dir = model_dir / "sentence_transformers" / "all-MiniLM-L6-v2"
    ft_dir.mkdir(parents=True)
    st_dir.mkdir(parents=True)
    (ft_dir / "lid.176.bin").write_bytes(b"ft")
    (st_dir / "config.json").write_text("{}", encoding="utf-8")
    (st_dir / "model.safetensors").write_bytes(b"st")

    seen_lang_inputs: list[str] = []

    class _FakeFTModel:
        def predict(self, text: str, k: int = 1) -> tuple[tuple[str, ...], np.ndarray]:
            seen_lang_inputs.append(text)
            code = "__label__es" if "Hola" in text else "__label__en"
            return (code,)[:k], np.array([0.95])[:k]

    class _FakeST:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def encode(self, texts: list[str], **_kw: Any) -> np.ndarray:
            return np.ones((len(texts), 384), dtype=np.float32)

    monkeypatch.setitem(
        sys.modules,
        "fasttext",
        types.SimpleNamespace(__version__="0.9.2-stub", load_model=lambda _p: _FakeFTModel()),
    )
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(__version__="3.3.0-stub", SentenceTransformer=_FakeST),
    )

    builder = FeatureBuilder(AIEngineSettings(model_dir=model_dir))
    nlp_bundle = builder.process_nlp(
        [{"segment_index": 0, "start_seconds": 1.0, "end_seconds": 3.5, "text": "Hola amigos"}],
        ocr_records=[
            FeatureRecord(
                name="ocr_text",
                value={"frame_index": 0, "text": "ENGLISH BANNER", "timestamp_seconds": 0.5},
                provenance=_prov("vision.ocr"),
            )
        ],
        include_sentiment=False,
        include_topics=False,
    )

    # Spoken text only used for language ID when spoken items exist
    assert seen_lang_inputs == ["Hola amigos"]
    assert nlp_bundle["language"]["language"] == "es"
    assert nlp_bundle["transcript_features"]["supported"] is False
    assert nlp_bundle["text_embeddings"][0]["start_seconds"] == 1.0
    assert nlp_bundle["text_embeddings"][0]["end_seconds"] == 3.5
    assert nlp_bundle["text_embeddings"][0]["timestamp_seconds"] == 1.0
    assert nlp_bundle["text_embeddings"][1]["timestamp_seconds"] == 0.5

    # Fallback to OCR when spoken transcript is empty
    ocr_only_bundle = builder.process_nlp(
        [],
        ocr_records=[
            FeatureRecord(
                name="ocr_text",
                value={"frame_index": 0, "text": "ENGLISH BANNER", "timestamp_seconds": 0.5},
                provenance=_prov("vision.ocr"),
            )
        ],
        include_transcript_features=False,
        include_sentiment=False,
        include_topics=False,
        include_text_embeddings=False,
    )
    assert ocr_only_bundle["language"]["language"] == "en"

    # build() must not silently drop multiple language/transcript_features records
    multi = builder.build(
        [
            FeatureRecord(
                name="detected_language",
                value={"language": "en", "confidence": 0.9},
                provenance=_prov("text.language_features"),
            ),
            FeatureRecord(
                name="detected_language",
                value={"language": "es", "confidence": 0.8},
                provenance=_prov("text.language_features"),
            ),
            FeatureRecord(
                name="transcript_linguistic_features",
                value={"word_count": 10},
                provenance=_prov("text.transcript_features"),
            ),
            FeatureRecord(
                name="transcript_language_limitation",
                value={"supported": False},
                provenance=_prov("text.transcript_features"),
            ),
        ],
        media_id="multi-check",
    )
    assert multi["language"]["language"] == "en"
    assert len(multi["language_detections"]) == 2
    assert multi["transcript_features"]["word_count"] == 10
    assert len(multi["transcript_feature_records"]) == 2


def test_vad_explicit_empty_directory_raises_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    empty_vad_dir = tmp_path / "vad_dir"
    empty_vad_dir.mkdir()
    wav_file = tmp_path / "audio.wav"
    with wave.open(str(wav_file), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)

    load_calls = {"count": 0}
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            no_grad=lambda: contextlib.nullcontext(),
            jit=types.SimpleNamespace(load=lambda *_a, **_kw: None),
            cuda=types.SimpleNamespace(is_available=lambda: False),
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "silero_vad",
        types.SimpleNamespace(
            load_silero_vad=lambda: load_calls.__setitem__("count", load_calls["count"] + 1)
        ),
    )

    detector = VoiceActivityDetector(AIEngineSettings(), local_path=empty_vad_dir)
    with pytest.raises(ModelLoadError):
        detector.detect(wav_file)
    assert load_calls["count"] == 0


def test_bertopic_scales_min_topic_size_for_minimum_docs_and_handles_all_outliers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    st_dir = model_dir / "sentence_transformers" / "all-MiniLM-L6-v2"
    st_dir.mkdir(parents=True)
    (st_dir / "config.json").write_text("{}", encoding="utf-8")
    (st_dir / "model.safetensors").write_bytes(b"st")

    captured: dict[str, Any] = {}

    class _FakeST:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def encode(self, texts: list[str], **_kw: Any) -> np.ndarray:
            return np.ones((len(texts), 384), dtype=np.float32)

    class _AllOutlierBERTopic:
        def __init__(self, **kwargs: Any) -> None:
            captured["bertopic_kwargs"] = kwargs

        def fit_transform(
            self, docs: list[str], embeddings: Any = None
        ) -> tuple[list[int], np.ndarray]:
            return [-1] * len(docs), np.zeros((len(docs), 1), dtype=np.float32)

        def get_topic_info(self) -> list[dict[str, Any]]:
            return [{"Topic": -1, "Name": "-1_outliers", "Count": 5}]

        def get_topic(self, _topic_id: int) -> list[tuple[str, float]]:
            return []

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(__version__="3.3.0-stub", SentenceTransformer=_FakeST),
    )
    monkeypatch.setitem(
        sys.modules,
        "bertopic",
        types.SimpleNamespace(__version__="0.16.4-stub", BERTopic=_AllOutlierBERTopic),
    )

    docs = [
        "First segment discusses creator video pacing clearly.",
        "Second segment covers audio noise reduction basics.",
        "Third segment talks about thumbnail brightness contrast.",
        "Fourth segment explains scene cut cadence timing.",
        "Fifth segment reviews transcript language detection.",
    ]
    records = TopicExtractor(AIEngineSettings(model_dir=model_dir)).extract(docs, max_topics=5)
    assert captured["bertopic_kwargs"]["min_topic_size"] == 2
    assert [r for r in records if r.name == "extracted_topic"] == []
    status = [r for r in records if r.name == "topic_extraction_status"][0].value
    assert isinstance(status, dict)
    assert status["sufficient_input"] is True
    assert status["extracted_topic_count"] == 0

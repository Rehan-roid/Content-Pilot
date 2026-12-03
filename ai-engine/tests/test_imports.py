"""Import, packaging, and Phase 1 boundary tests for all documented AI Engine modules."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from audio.audio_features import AudioFeatureExtractor
from audio.emotion_features import EmotionFeatureExtractor
from audio.noise_quality import NoiseQualityAnalyzer
from audio.pacing import PacingAnalyzer
from audio.speaker_diarization import SpeakerDiarizer
from audio.transcription import AudioTranscriber
from audio.vad import VoiceActivityDetector
from foundation import AIEngineSettings, BaseFeatureExtractor, MediaInputError
from fusion.feature_builder import FeatureBuilder
from fusion.timestamp_alignment import TimestampAligner
from text.language_features import LanguageFeatureExtractor
from text.sentiment import SentimentAnalyzer
from text.text_embeddings import TextEmbeddingExtractor
from text.topic_extraction import TopicExtractor
from text.transcript_features import TranscriptFeatureExtractor
from video.frame_extractor import FrameExtractor
from video.metadata_extractor import MetadataExtractor
from video.scene_detector import SceneDetector
from vision.face_tracking import FaceTracker
from vision.image_embeddings import ImageEmbeddingExtractor
from vision.ocr import OCRExtractor
from vision.thumbnail_metrics import ThumbnailMetricsExtractor
from vision.visual_features import VisualFeatureExtractor

DOCUMENTED_MODULES: tuple[str, ...] = (
    "foundation",
    "video.frame_extractor",
    "video.scene_detector",
    "video.metadata_extractor",
    "audio.transcription",
    "audio.vad",
    "audio.audio_features",
    "audio.noise_quality",
    "audio.pacing",
    "audio.speaker_diarization",
    "audio.emotion_features",
    "vision.image_embeddings",
    "vision.visual_features",
    "vision.thumbnail_metrics",
    "vision.ocr",
    "vision.face_tracking",
    "text.transcript_features",
    "text.text_embeddings",
    "text.sentiment",
    "text.topic_extraction",
    "text.language_features",
    "fusion.feature_builder",
    "fusion.timestamp_alignment",
    "model_adapters.whisper_adapter",
    "model_adapters.clip_adapter",
)


@pytest.mark.parametrize("module_name", DOCUMENTED_MODULES)
def test_module_imports_reliably(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module.__name__ == module_name


@pytest.mark.parametrize(
    ("extractor_cls", "expected_module"),
    [
        (FrameExtractor, "video.frame_extractor"),
        (SceneDetector, "video.scene_detector"),
        (MetadataExtractor, "video.metadata_extractor"),
        (AudioTranscriber, "audio.transcription"),
        (VoiceActivityDetector, "audio.vad"),
        (AudioFeatureExtractor, "audio.audio_features"),
        (NoiseQualityAnalyzer, "audio.noise_quality"),
        (PacingAnalyzer, "audio.pacing"),
        (SpeakerDiarizer, "audio.speaker_diarization"),
        (EmotionFeatureExtractor, "audio.emotion_features"),
        (ImageEmbeddingExtractor, "vision.image_embeddings"),
        (VisualFeatureExtractor, "vision.visual_features"),
        (ThumbnailMetricsExtractor, "vision.thumbnail_metrics"),
        (OCRExtractor, "vision.ocr"),
        (FaceTracker, "vision.face_tracking"),
        (TranscriptFeatureExtractor, "text.transcript_features"),
        (TextEmbeddingExtractor, "text.text_embeddings"),
        (SentimentAnalyzer, "text.sentiment"),
        (TopicExtractor, "text.topic_extraction"),
        (LanguageFeatureExtractor, "text.language_features"),
        (FeatureBuilder, "fusion.feature_builder"),
        (TimestampAligner, "fusion.timestamp_alignment"),
    ],
)
def test_extractors_initialize_and_build_provenance(
    extractor_cls: type[BaseFeatureExtractor],
    expected_module: str,
) -> None:
    extractor = extractor_cls(AIEngineSettings())
    provenance = extractor.build_provenance("phase1-test")
    assert provenance.module == expected_module
    assert provenance.method == "phase1-test"
    assert provenance.extracted_at.tzinfo is not None


def test_phase2_deferred_modules_and_input_validation() -> None:
    settings = AIEngineSettings()
    dummy_path = Path("nonexistent.bin")

    # Phase 2A-2D modules handle empty or invalid inputs cleanly without fake outputs
    with pytest.raises(MediaInputError):
        FrameExtractor(settings).extract(dummy_path)
    with pytest.raises(MediaInputError):
        AudioTranscriber(settings).transcribe(dummy_path)
    with pytest.raises(MediaInputError):
        VoiceActivityDetector(settings).detect(dummy_path)
    with pytest.raises(MediaInputError):
        AudioFeatureExtractor(settings).extract(dummy_path)
    with pytest.raises(MediaInputError):
        NoiseQualityAnalyzer(settings).analyze(dummy_path)
    with pytest.raises(MediaInputError):
        PacingAnalyzer(settings).analyze([], duration_seconds=0.0)
    with pytest.raises(MediaInputError):
        VisualFeatureExtractor(settings).extract([dummy_path])
    with pytest.raises(MediaInputError):
        FaceTracker(settings).track([dummy_path])
    with pytest.raises(MediaInputError):
        OCRExtractor(settings).extract([dummy_path])
    with pytest.raises(MediaInputError):
        LanguageFeatureExtractor(settings).extract("   ")
    assert ImageEmbeddingExtractor(settings).extract([]) == []
    assert TranscriptFeatureExtractor(settings).extract([]) == []
    assert SentimentAnalyzer(settings).analyze([]) == []
    assert TextEmbeddingExtractor(settings).extract([]) == []
    assert TopicExtractor(settings).extract(["too short"])[0].name == "topic_extraction_status"
    assert TimestampAligner(settings).align([]) == []
    empty_bundle = FeatureBuilder(settings).build([], media_id="media-1")
    assert empty_bundle["record_count"] == 0

    # Remaining deferred modules keep NotImplementedError
    with pytest.raises(NotImplementedError):
        SpeakerDiarizer(settings).diarize(dummy_path)
    with pytest.raises(NotImplementedError):
        EmotionFeatureExtractor(settings).extract(dummy_path)
    with pytest.raises(NotImplementedError):
        ThumbnailMetricsExtractor(settings).extract(dummy_path)

"""Multimodal feature builder and Phase 2A/2B/2C/2D orchestration path.

Combines modality-specific ``FeatureRecord`` outputs into a structured,
provenance-carrying bundle and provides end-to-end orchestration for Phase 2A
(video + Whisper transcription), Phase 2B (Silero VAD, Librosa acoustic
features, noise quality, pacing), Phase 2C (CLIP embeddings, visual statistics,
YuNet face tracking, PaddleOCR PP-OCRv5), and Phase 2D (fastText language ID,
spaCy transcript features, RoBERTa sentiment, BERTopic, MiniLM text embeddings).
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from audio.audio_features import AudioFeatureExtractor
from audio.noise_quality import NoiseQualityAnalyzer
from audio.pacing import PacingAnalyzer
from audio.transcription import AudioTranscriber, extract_audio_from_video
from audio.vad import VoiceActivityDetector
from foundation import (
    BaseFeatureExtractor,
    FeatureRecord,
    MediaInputError,
    get_logger,
    validate_audio_file,
    validate_media_file,
    validate_timestamps_alignment,
)
from fusion.timestamp_alignment import TimestampAligner
from model_adapters.clip_adapter import CLIPAdapter
from model_adapters.whisper_adapter import WhisperAdapter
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
from vision.visual_features import VisualFeatureExtractor

logger = get_logger(__name__)


class FeatureBuilder(BaseFeatureExtractor):
    """Combines modality-specific feature records into a unified feature set."""

    module_name = "fusion.feature_builder"
    schema_version = "2a.1"

    def build(
        self,
        records: Sequence[FeatureRecord],
        *,
        media_id: str,
    ) -> dict[str, Any]:
        """Assemble normalized, provenance-carrying feature sets."""
        cleaned_media_id = media_id.strip()
        if not cleaned_media_id:
            raise MediaInputError(
                "media_id must not be empty when building a feature bundle.",
                context={"media_id": media_id},
            )

        serialized_records: list[dict[str, Any]] = []
        by_modality: dict[str, list[dict[str, Any]]] = {}
        by_module: dict[str, list[dict[str, Any]]] = {}

        metadata_values: dict[str, Any] = {}
        frames: list[dict[str, Any]] = []
        scenes: list[dict[str, Any]] = []
        transcript_segments: list[dict[str, Any]] = []
        vad_segments: list[dict[str, Any]] = []
        audio_features: dict[str, Any] = {}
        noise_quality: dict[str, Any] = {}
        pacing: dict[str, Any] = {}
        image_embeddings: list[dict[str, Any]] = []
        visual_frame_features: list[dict[str, Any]] = []
        visual_features_summary: dict[str, Any] = {}
        face_detections: list[dict[str, Any]] = []
        face_tracking_summary: dict[str, Any] = {}
        ocr_texts: list[dict[str, Any]] = []
        language_info: dict[str, Any] = {}
        language_detections: list[dict[str, Any]] = []
        transcript_features: dict[str, Any] = {}
        transcript_feature_records: list[dict[str, Any]] = []
        text_sentiment: list[dict[str, Any]] = []
        extracted_topics: list[dict[str, Any]] = []
        topic_status: dict[str, Any] = {}
        topic_statuses: list[dict[str, Any]] = []
        text_embeddings: list[dict[str, Any]] = []
        aligned_windows: list[dict[str, Any]] = []

        for record in records:
            item = record.model_dump(mode="json")
            serialized_records.append(item)

            module_name = record.provenance.module
            modality = module_name.split(".", 1)[0] if "." in module_name else module_name
            by_modality.setdefault(modality, []).append(item)
            by_module.setdefault(module_name, []).append(item)

            if module_name == "video.metadata_extractor":
                metadata_values[record.name] = record.value
            elif record.name == "video_frame" and isinstance(record.value, dict):
                frames.append(record.value)
            elif record.name == "scene_transition" and isinstance(record.value, dict):
                scenes.append(record.value)
            elif record.name == "transcript_segment" and isinstance(record.value, dict):
                transcript_segments.append(record.value)
            elif (
                module_name == "audio.vad"
                and record.name == "speech_segment"
                and isinstance(record.value, dict)
            ):
                vad_segments.append(record.value)
            elif module_name == "audio.audio_features":
                audio_features[record.name] = record.value
            elif module_name == "audio.noise_quality":
                noise_quality[record.name] = record.value
            elif module_name == "audio.pacing":
                pacing[record.name] = record.value
            elif (
                module_name == "vision.image_embeddings"
                and record.name == "image_embedding"
                and isinstance(record.value, dict)
            ):
                image_embeddings.append(record.value)
            elif module_name == "vision.visual_features" and isinstance(record.value, dict):
                if record.name == "visual_frame_features":
                    visual_frame_features.append(record.value)
                elif record.name == "visual_features_summary":
                    visual_features_summary = record.value
            elif module_name == "vision.face_tracking" and isinstance(record.value, dict):
                if record.name == "face_detection":
                    face_detections.append(record.value)
                elif record.name == "face_tracking_summary":
                    face_tracking_summary = record.value
            elif (
                module_name == "vision.ocr"
                and record.name == "ocr_text"
                and isinstance(record.value, dict)
            ):
                ocr_texts.append(record.value)
            elif (
                module_name == "text.language_features"
                and record.name == "detected_language"
                and isinstance(record.value, dict)
            ):
                language_detections.append(record.value)
                if not language_info:
                    language_info = record.value
            elif module_name == "text.transcript_features" and isinstance(record.value, dict):
                transcript_feature_records.append(record.value)
                if not transcript_features:
                    transcript_features = record.value
            elif (
                module_name == "text.sentiment"
                and record.name == "text_sentiment"
                and isinstance(record.value, dict)
            ):
                text_sentiment.append(record.value)
            elif module_name == "text.topic_extraction" and isinstance(record.value, dict):
                if record.name == "extracted_topic":
                    extracted_topics.append(record.value)
                elif record.name == "topic_extraction_status":
                    topic_statuses.append(record.value)
                    if not topic_status:
                        topic_status = record.value
            elif (
                module_name == "text.text_embeddings"
                and record.name == "text_embedding"
                and isinstance(record.value, dict)
            ):
                text_embeddings.append(record.value)
            elif (
                module_name == "fusion.timestamp_alignment"
                and record.name == "aligned_time_window"
                and isinstance(record.value, dict)
            ):
                aligned_windows.append(record.value)

        return {
            "schema_version": self.schema_version,
            "media_id": cleaned_media_id,
            "built_at": datetime.now(UTC).isoformat(),
            "record_count": len(serialized_records),
            "modalities": sorted(by_modality.keys()),
            "modules": sorted(by_module.keys()),
            "by_modality": by_modality,
            "metadata": metadata_values,
            "frames": frames,
            "scenes": scenes,
            "transcript_segments": transcript_segments,
            "vad_segments": vad_segments,
            "audio_features": audio_features,
            "noise_quality": noise_quality,
            "pacing": pacing,
            "image_embeddings": image_embeddings,
            "visual_features": {
                "frames": visual_frame_features,
                "summary": visual_features_summary,
            },
            "face_detections": face_detections,
            "face_tracking_summary": face_tracking_summary,
            "ocr_texts": ocr_texts,
            "language": language_info,
            "language_detections": language_detections,
            "transcript_features": transcript_features,
            "transcript_feature_records": transcript_feature_records,
            "text_sentiment": text_sentiment,
            "topics": {
                "items": extracted_topics,
                "status": topic_status,
                "statuses": topic_statuses,
            },
            "text_embeddings": text_embeddings,
            "aligned_windows": aligned_windows,
            "records": serialized_records,
        }

    def _extract_audio_intelligence_records(
        self,
        audio_path: Path,
        *,
        transcript_records: Sequence[FeatureRecord],
        sample_rate: int = 16000,
        vad_threshold: float = 0.5,
        min_pause_seconds: float = 0.15,
        vad_detector: VoiceActivityDetector | None = None,
    ) -> list[FeatureRecord]:
        resolved_audio = validate_audio_file(audio_path)

        noise_records = NoiseQualityAnalyzer(self.settings).analyze(resolved_audio)
        acoustic_records = AudioFeatureExtractor(self.settings).extract(
            resolved_audio,
            sample_rate=sample_rate,
        )
        active_vad = vad_detector or VoiceActivityDetector(self.settings)
        vad_records = active_vad.detect(resolved_audio, threshold=vad_threshold)

        duration_seconds = _resolve_audio_duration(noise_records, acoustic_records)
        pacing_records = PacingAnalyzer(self.settings).analyze(
            transcript_records if transcript_records else vad_records,
            duration_seconds=duration_seconds,
            vad_segments=vad_records if transcript_records else None,
            min_pause_seconds=min_pause_seconds,
        )

        return [
            *noise_records,
            *acoustic_records,
            *vad_records,
            *pacing_records,
        ]

    def _extract_visual_intelligence_records(
        self,
        frame_paths: Sequence[Path],
        *,
        timestamps_seconds: Sequence[float] | None = None,
        include_visual_features: bool = True,
        include_image_embeddings: bool = True,
        include_face_tracking: bool = True,
        include_ocr: bool = True,
        clip_adapter: CLIPAdapter | None = None,
        face_tracker: FaceTracker | None = None,
        ocr_extractor: OCRExtractor | None = None,
    ) -> list[FeatureRecord]:
        validated_ts = validate_timestamps_alignment(frame_paths, timestamps_seconds)
        if not frame_paths:
            return []

        records: list[FeatureRecord] = []
        if include_visual_features:
            records.extend(
                VisualFeatureExtractor(self.settings).extract(
                    frame_paths,
                    timestamps_seconds=validated_ts,
                )
            )
        if include_image_embeddings:
            records.extend(
                ImageEmbeddingExtractor(self.settings).extract(
                    frame_paths,
                    adapter=clip_adapter,
                    timestamps_seconds=validated_ts,
                )
            )
        if include_face_tracking:
            tracker = face_tracker or FaceTracker(self.settings)
            records.extend(
                tracker.track(
                    frame_paths,
                    timestamps_seconds=validated_ts,
                )
            )
        if include_ocr:
            ocr = ocr_extractor or OCRExtractor(self.settings)
            records.extend(
                ocr.extract(
                    frame_paths,
                    timestamps_seconds=validated_ts,
                )
            )
        return records

    def _extract_nlp_intelligence_records(
        self,
        transcript_segments: Sequence[Mapping[str, Any] | FeatureRecord],
        *,
        ocr_records: Sequence[Mapping[str, Any] | FeatureRecord] | None = None,
        include_language_detection: bool = True,
        include_transcript_features: bool = True,
        include_sentiment: bool = True,
        include_topics: bool = True,
        include_text_embeddings: bool = True,
        language_extractor: LanguageFeatureExtractor | None = None,
        transcript_extractor: TranscriptFeatureExtractor | None = None,
        sentiment_analyzer: SentimentAnalyzer | None = None,
        topic_extractor: TopicExtractor | None = None,
        text_embedding_extractor: TextEmbeddingExtractor | None = None,
    ) -> list[FeatureRecord]:
        spoken_items = _extract_text_entries(transcript_segments)
        ocr_items = _extract_text_entries(ocr_records or [])

        combined_texts = [item["text"] for item in spoken_items] + [
            item["text"] for item in ocr_items
        ]
        if not combined_texts:
            return []

        records: list[FeatureRecord] = []
        detected_language: str | None = None

        if include_language_detection:
            lang_ext = language_extractor or LanguageFeatureExtractor(self.settings)
            lang_input_texts = (
                [item["text"] for item in spoken_items]
                if spoken_items
                else [item["text"] for item in ocr_items]
            )
            lang_records = lang_ext.extract(" ".join(lang_input_texts))
            records.extend(lang_records)
            if lang_records and isinstance(lang_records[0].value, dict):
                detected_language = str(lang_records[0].value.get("language") or "").strip() or None

        if include_transcript_features and spoken_items:
            t_ext = transcript_extractor or TranscriptFeatureExtractor(self.settings)
            records.extend(t_ext.extract(transcript_segments, language=detected_language))

        if include_sentiment and spoken_items:
            sent_ext = sentiment_analyzer or SentimentAnalyzer(self.settings)
            records.extend(
                sent_ext.analyze(
                    [item["text"] for item in spoken_items],
                    segment_metadata=[item["metadata"] for item in spoken_items],
                )
            )

        if include_topics:
            top_ext = topic_extractor or TopicExtractor(self.settings)
            records.extend(top_ext.extract(combined_texts))

        if include_text_embeddings:
            emb_ext = text_embedding_extractor or TextEmbeddingExtractor(self.settings)
            all_items = [*spoken_items, *ocr_items]
            timestamps = (
                [item["timestamp_seconds"] for item in all_items]
                if all(item["timestamp_seconds"] is not None for item in all_items)
                else None
            )
            records.extend(
                emb_ext.extract(
                    [item["text"] for item in all_items],
                    timestamps_seconds=timestamps,
                    segment_metadata=[item["metadata"] for item in all_items],
                )
            )

        return records

    def process_audio(
        self,
        audio_path: Path,
        *,
        media_id: str | None = None,
        sample_rate: int = 16000,
        vad_threshold: float = 0.5,
        min_pause_seconds: float = 0.15,
        include_transcription: bool = True,
        whisper_adapter: WhisperAdapter | None = None,
        vad_detector: VoiceActivityDetector | None = None,
        language: str | None = None,
        include_nlp_intelligence: bool = False,
        include_language_detection: bool = True,
        include_transcript_features: bool = True,
        include_sentiment: bool = True,
        include_topics: bool = True,
        include_text_embeddings: bool = True,
        language_extractor: LanguageFeatureExtractor | None = None,
        transcript_extractor: TranscriptFeatureExtractor | None = None,
        sentiment_analyzer: SentimentAnalyzer | None = None,
        topic_extractor: TopicExtractor | None = None,
        text_embedding_extractor: TextEmbeddingExtractor | None = None,
    ) -> dict[str, Any]:
        """Run Phase 2B audio intelligence (and optional Phase 2D NLP) over audio."""
        resolved_audio = validate_audio_file(audio_path)
        resolved_media_id = media_id.strip() if media_id else resolved_audio.stem

        transcript_records: list[FeatureRecord] = []
        if include_transcription:
            transcript_records = AudioTranscriber(self.settings).transcribe(
                resolved_audio,
                adapter=whisper_adapter,
                language=language,
            )

        audio_intel_records = self._extract_audio_intelligence_records(
            resolved_audio,
            transcript_records=transcript_records,
            sample_rate=sample_rate,
            vad_threshold=vad_threshold,
            min_pause_seconds=min_pause_seconds,
            vad_detector=vad_detector,
        )

        nlp_records: list[FeatureRecord] = []
        if include_nlp_intelligence and transcript_records:
            nlp_records = self._extract_nlp_intelligence_records(
                transcript_records,
                include_language_detection=include_language_detection,
                include_transcript_features=include_transcript_features,
                include_sentiment=include_sentiment,
                include_topics=include_topics,
                include_text_embeddings=include_text_embeddings,
                language_extractor=language_extractor,
                transcript_extractor=transcript_extractor,
                sentiment_analyzer=sentiment_analyzer,
                topic_extractor=topic_extractor,
                text_embedding_extractor=text_embedding_extractor,
            )

        all_records: list[FeatureRecord] = [
            *transcript_records,
            *audio_intel_records,
            *nlp_records,
        ]
        return self.build(all_records, media_id=resolved_media_id)

    def process_visual(
        self,
        frame_paths: Sequence[Path],
        *,
        media_id: str = "visual-frames",
        timestamps_seconds: Sequence[float] | None = None,
        include_visual_features: bool = True,
        include_image_embeddings: bool = True,
        include_face_tracking: bool = True,
        include_ocr: bool = True,
        clip_adapter: CLIPAdapter | None = None,
        face_tracker: FaceTracker | None = None,
        ocr_extractor: OCRExtractor | None = None,
    ) -> dict[str, Any]:
        """Run Phase 2C visual intelligence over sampled frames without re-extracting."""
        visual_records = self._extract_visual_intelligence_records(
            frame_paths,
            timestamps_seconds=timestamps_seconds,
            include_visual_features=include_visual_features,
            include_image_embeddings=include_image_embeddings,
            include_face_tracking=include_face_tracking,
            include_ocr=include_ocr,
            clip_adapter=clip_adapter,
            face_tracker=face_tracker,
            ocr_extractor=ocr_extractor,
        )
        return self.build(visual_records, media_id=media_id)

    def process_nlp(
        self,
        transcript_segments: Sequence[Mapping[str, Any] | FeatureRecord],
        *,
        ocr_records: Sequence[Mapping[str, Any] | FeatureRecord] | None = None,
        media_id: str = "nlp-transcript",
        include_language_detection: bool = True,
        include_transcript_features: bool = True,
        include_sentiment: bool = True,
        include_topics: bool = True,
        include_text_embeddings: bool = True,
        language_extractor: LanguageFeatureExtractor | None = None,
        transcript_extractor: TranscriptFeatureExtractor | None = None,
        sentiment_analyzer: SentimentAnalyzer | None = None,
        topic_extractor: TopicExtractor | None = None,
        text_embedding_extractor: TextEmbeddingExtractor | None = None,
    ) -> dict[str, Any]:
        """Run Phase 2D NLP intelligence over existing transcript/OCR records."""
        nlp_records = self._extract_nlp_intelligence_records(
            transcript_segments,
            ocr_records=ocr_records,
            include_language_detection=include_language_detection,
            include_transcript_features=include_transcript_features,
            include_sentiment=include_sentiment,
            include_topics=include_topics,
            include_text_embeddings=include_text_embeddings,
            language_extractor=language_extractor,
            transcript_extractor=transcript_extractor,
            sentiment_analyzer=sentiment_analyzer,
            topic_extractor=topic_extractor,
            text_embedding_extractor=text_embedding_extractor,
        )
        return self.build(nlp_records, media_id=media_id)

    def process_video(
        self,
        video_path: Path,
        *,
        media_id: str | None = None,
        audio_path: Path | None = None,
        sample_fps: float = 1.0,
        scene_threshold: float = 0.3,
        frame_output_dir: Path | None = None,
        whisper_adapter: WhisperAdapter | None = None,
        language: str | None = None,
        include_audio_intelligence: bool = False,
        audio_sample_rate: int = 16000,
        vad_threshold: float = 0.5,
        min_pause_seconds: float = 0.15,
        vad_detector: VoiceActivityDetector | None = None,
        include_visual_intelligence: bool = False,
        include_image_embeddings: bool = True,
        include_face_tracking: bool = True,
        include_ocr: bool = True,
        clip_adapter: CLIPAdapter | None = None,
        face_tracker: FaceTracker | None = None,
        ocr_extractor: OCRExtractor | None = None,
        include_nlp_intelligence: bool = False,
        include_language_detection: bool = True,
        include_transcript_features: bool = True,
        include_sentiment: bool = True,
        include_topics: bool = True,
        include_text_embeddings: bool = True,
        language_extractor: LanguageFeatureExtractor | None = None,
        transcript_extractor: TranscriptFeatureExtractor | None = None,
        sentiment_analyzer: SentimentAnalyzer | None = None,
        topic_extractor: TopicExtractor | None = None,
        text_embedding_extractor: TextEmbeddingExtractor | None = None,
        include_timestamp_alignment: bool = False,
        alignment_window_seconds: float = 1.0,
    ) -> dict[str, Any]:
        """Run the end-to-end Phase 2A (and optional Phase 2B/2C/2D) video pipeline."""
        resolved_video = validate_media_file(video_path, label="video")
        resolved_media_id = media_id.strip() if media_id else resolved_video.stem

        metadata_records = MetadataExtractor(self.settings).extract(resolved_video)
        scene_records = SceneDetector(self.settings).detect(
            resolved_video,
            threshold=scene_threshold,
        )

        frame_records: list[FeatureRecord]
        visual_records: list[FeatureRecord] = []

        with ExitStack() as stack:
            effective_frame_dir = frame_output_dir
            ephemeral_frames = False
            if include_visual_intelligence and effective_frame_dir is None:
                effective_frame_dir = Path(
                    stack.enter_context(tempfile.TemporaryDirectory(prefix="ai_engine_frames_"))
                )
                ephemeral_frames = True

            frame_records = FrameExtractor(self.settings).extract(
                resolved_video,
                sample_fps=sample_fps,
                output_dir=effective_frame_dir,
            )
            if include_visual_intelligence:
                frame_paths, frame_timestamps = _collect_frame_inputs(frame_records)
                visual_records = self._extract_visual_intelligence_records(
                    frame_paths,
                    timestamps_seconds=frame_timestamps,
                    include_visual_features=True,
                    include_image_embeddings=include_image_embeddings,
                    include_face_tracking=include_face_tracking,
                    include_ocr=include_ocr,
                    clip_adapter=clip_adapter,
                    face_tracker=face_tracker,
                    ocr_extractor=ocr_extractor,
                )
                if ephemeral_frames:
                    frame_records = _strip_ephemeral_frame_paths(frame_records)
                    visual_records = _strip_ephemeral_frame_paths(visual_records)

        transcriber = AudioTranscriber(self.settings)
        audio_intel_records: list[FeatureRecord] = []

        if audio_path is not None:
            transcript_records = transcriber.transcribe(
                audio_path,
                adapter=whisper_adapter,
                language=language,
            )
            if include_audio_intelligence:
                audio_intel_records = self._extract_audio_intelligence_records(
                    audio_path,
                    transcript_records=transcript_records,
                    sample_rate=audio_sample_rate,
                    vad_threshold=vad_threshold,
                    min_pause_seconds=min_pause_seconds,
                    vad_detector=vad_detector,
                )
        else:
            with tempfile.TemporaryDirectory(prefix="ai_engine_audio_") as tmp_dir:
                extracted_wav = extract_audio_from_video(
                    resolved_video,
                    Path(tmp_dir) / f"{resolved_video.stem}.wav",
                )
                transcript_records = transcriber.transcribe(
                    extracted_wav,
                    adapter=whisper_adapter,
                    language=language,
                )
                if include_audio_intelligence:
                    audio_intel_records = self._extract_audio_intelligence_records(
                        extracted_wav,
                        transcript_records=transcript_records,
                        sample_rate=audio_sample_rate,
                        vad_threshold=vad_threshold,
                        min_pause_seconds=min_pause_seconds,
                        vad_detector=vad_detector,
                    )

        nlp_records: list[FeatureRecord] = []
        if include_nlp_intelligence:
            ocr_only = [rec for rec in visual_records if rec.name == "ocr_text"]
            nlp_records = self._extract_nlp_intelligence_records(
                transcript_records,
                ocr_records=ocr_only,
                include_language_detection=include_language_detection,
                include_transcript_features=include_transcript_features,
                include_sentiment=include_sentiment,
                include_topics=include_topics,
                include_text_embeddings=include_text_embeddings,
                language_extractor=language_extractor,
                transcript_extractor=transcript_extractor,
                sentiment_analyzer=sentiment_analyzer,
                topic_extractor=topic_extractor,
                text_embedding_extractor=text_embedding_extractor,
            )

        all_records: list[FeatureRecord] = [
            *metadata_records,
            *frame_records,
            *scene_records,
            *transcript_records,
            *audio_intel_records,
            *visual_records,
            *nlp_records,
        ]
        if include_timestamp_alignment:
            aligned_records = TimestampAligner(self.settings).align(
                all_records,
                window_seconds=alignment_window_seconds,
            )
            all_records.extend(aligned_records)

        return self.build(all_records, media_id=resolved_media_id)


def _strip_ephemeral_frame_paths(records: Sequence[FeatureRecord]) -> list[FeatureRecord]:
    sanitized: list[FeatureRecord] = []
    for record in records:
        if isinstance(record.value, dict) and (
            "output_path" in record.value or "image_path" in record.value
        ):
            clean_val = {
                k: v for k, v in record.value.items() if k not in ("output_path", "image_path")
            }
            sanitized.append(record.model_copy(update={"value": clean_val}))
        else:
            sanitized.append(record)
    return sanitized


def _extract_text_entries(
    items: Sequence[Mapping[str, Any] | FeatureRecord],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        raw: Mapping[str, Any]
        if isinstance(item, FeatureRecord):
            if not isinstance(item.value, Mapping):
                continue
            raw = item.value
        else:
            raw = item
        text = str(raw.get("text", "")).strip()
        if not text:
            continue
        meta: dict[str, Any] = {
            "segment_index": int(raw.get("segment_index", raw.get("frame_index", idx))),
        }
        ts: float | None = None
        if "start_seconds" in raw and raw["start_seconds"] is not None:
            ts = float(raw["start_seconds"])
            meta["start_seconds"] = ts
        if "end_seconds" in raw and raw["end_seconds"] is not None:
            meta["end_seconds"] = float(raw["end_seconds"])
        if "timestamp_seconds" in raw and raw["timestamp_seconds"] is not None:
            ts = float(raw["timestamp_seconds"])
            meta["timestamp_seconds"] = ts
        entries.append({"text": text, "metadata": meta, "timestamp_seconds": ts})
    return entries


def _collect_frame_inputs(
    frame_records: Sequence[FeatureRecord],
) -> tuple[list[Path], list[float]]:
    paths: list[Path] = []
    timestamps: list[float] = []
    for record in frame_records:
        if record.name != "video_frame" or not isinstance(record.value, dict):
            continue
        output_path = record.value.get("output_path")
        ts = record.value.get("timestamp_seconds")
        if output_path is None or ts is None:
            continue
        paths.append(Path(str(output_path)))
        timestamps.append(float(ts))
    return paths, timestamps


def _resolve_audio_duration(
    noise_records: Sequence[FeatureRecord],
    acoustic_records: Sequence[FeatureRecord],
) -> float:
    for record in noise_records:
        if (
            record.name == "noise_quality_summary"
            and isinstance(record.value, dict)
            and "duration_seconds" in record.value
        ):
            duration = float(record.value["duration_seconds"])
            if duration > 0.0:
                return duration
    for record in acoustic_records:
        if record.name == "audio_duration_seconds" and isinstance(record.value, int | float):
            duration = float(record.value)
            if duration > 0.0:
                return duration
    raise MediaInputError("Unable to determine positive audio duration for pacing analysis.")

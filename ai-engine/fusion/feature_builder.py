"""Multimodal feature builder and Phase 2A orchestration path.

Combines modality-specific ``FeatureRecord`` outputs into a structured,
provenance-carrying bundle and provides a minimal end-to-end Phase 2A
orchestration entry point over video metadata, frame sampling, scene
detection, audio extraction/input, and local Whisper transcription.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from audio.transcription import AudioTranscriber, extract_audio_from_video
from foundation import (
    BaseFeatureExtractor,
    FeatureRecord,
    MediaInputError,
    get_logger,
    validate_media_file,
)
from model_adapters.whisper_adapter import WhisperAdapter
from video.frame_extractor import FrameExtractor
from video.metadata_extractor import MetadataExtractor
from video.scene_detector import SceneDetector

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
            "records": serialized_records,
        }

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
    ) -> dict[str, Any]:
        """Run the end-to-end Phase 2A video and Whisper transcription pipeline."""
        resolved_video = validate_media_file(video_path, label="video")
        resolved_media_id = media_id.strip() if media_id else resolved_video.stem

        metadata_records = MetadataExtractor(self.settings).extract(resolved_video)
        frame_records = FrameExtractor(self.settings).extract(
            resolved_video,
            sample_fps=sample_fps,
            output_dir=frame_output_dir,
        )
        scene_records = SceneDetector(self.settings).detect(
            resolved_video,
            threshold=scene_threshold,
        )

        transcriber = AudioTranscriber(self.settings)
        if audio_path is not None:
            transcript_records = transcriber.transcribe(
                audio_path,
                adapter=whisper_adapter,
                language=language,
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

        all_records: list[FeatureRecord] = [
            *metadata_records,
            *frame_records,
            *scene_records,
            *transcript_records,
        ]
        return self.build(all_records, media_id=resolved_media_id)

"""Audio speech-to-text transcription implementation (Phase 2A).

Coordinates local audio validation, optional FFmpeg audio extraction from
video files, and timestamped transcription via ``WhisperAdapter``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from foundation import (
    BaseFeatureExtractor,
    DependencyNotAvailableError,
    FeatureRecord,
    MediaInputError,
    get_logger,
    validate_media_file,
)
from model_adapters.whisper_adapter import WhisperAdapter, validate_audio_input

logger = get_logger(__name__)


def extract_audio_from_video(video_path: Path, output_wav_path: Path) -> Path:
    """Extract a 16 kHz mono PCM WAV track from a video file using FFmpeg."""
    resolved_video = validate_media_file(video_path, label="video")
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise DependencyNotAvailableError(
            "System 'ffmpeg' binary is required on PATH to extract audio from video.",
            context={"binary": "ffmpeg", "purpose": "video audio extraction"},
        )

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(resolved_video),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_wav_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise MediaInputError(
            "FFmpeg failed to extract an audio stream from the video file.",
            context={"video": resolved_video.name, "returncode": completed.returncode},
        )

    return validate_audio_input(output_wav_path)


class AudioTranscriber(BaseFeatureExtractor):
    """Produces timestamped speech transcripts from local audio tracks."""

    module_name = "audio.transcription"

    def transcribe(
        self,
        audio_path: Path,
        *,
        adapter: WhisperAdapter | None = None,
        language: str | None = None,
    ) -> list[FeatureRecord]:
        """Transcribe local audio using a configured ``WhisperAdapter``."""
        resolved_audio = validate_audio_input(audio_path)
        active_adapter = adapter or WhisperAdapter(self.settings)

        result: dict[str, Any] = active_adapter.transcribe(
            resolved_audio,
            language=language,
        )
        segments = result.get("segments") or []
        detected_language = result.get("language")

        provenance = self.build_provenance(
            "faster_whisper",
            model_id=active_adapter.spec.model_name,
            model_version=active_adapter.spec.backend,
        )

        records: list[FeatureRecord] = []
        for idx, segment in enumerate(segments):
            text = str(segment.get("text", "")).strip()
            if not text:
                continue
            start_seconds = float(segment["start"])
            end_seconds = float(segment["end"])
            records.append(
                FeatureRecord(
                    name="transcript_segment",
                    value={
                        "segment_index": idx,
                        "start_seconds": round(start_seconds, 6),
                        "end_seconds": round(end_seconds, 6),
                        "text": text,
                        "language": detected_language,
                    },
                    unit="segment",
                    provenance=provenance,
                )
            )

        self.logger.debug(
            "Transcribed %d segments from '%s' (language=%s)",
            len(records),
            resolved_audio.name,
            detected_language,
        )
        return records

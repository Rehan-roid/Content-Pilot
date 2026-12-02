"""Audio speech-to-text transcription interface (Phase 1 foundation).

Prepared for Phase 2 local OpenAI Whisper integration via ``WhisperAdapter``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

if TYPE_CHECKING:
    from model_adapters.whisper_adapter import WhisperAdapter

logger = get_logger(__name__)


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
        """Transcribe local audio using a configured Whisper adapter (Phase 2)."""
        raise NotImplementedError("Audio transcription is deferred to Phase 2.")

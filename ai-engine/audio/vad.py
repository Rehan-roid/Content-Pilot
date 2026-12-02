"""Voice activity detection (VAD) interface (Phase 1 foundation).

Prepared for Phase 2 local Silero VAD integration.
"""

from __future__ import annotations

from pathlib import Path

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class VoiceActivityDetector(BaseFeatureExtractor):
    """Detects speech and non-speech intervals in local audio."""

    module_name = "audio.vad"

    def detect(
        self,
        audio_path: Path,
        *,
        threshold: float = 0.5,
    ) -> list[FeatureRecord]:
        """Identify speech segments using Silero VAD (Phase 2)."""
        raise NotImplementedError(
            "Voice activity detection with Silero VAD is deferred to Phase 2."
        )

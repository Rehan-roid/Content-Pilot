"""Vocal emotion and prosody feature extraction interface (Phase 1 foundation).

Prepared for Phase 2 prosodic energy, pitch variance, and vocal affect signals.
"""

from __future__ import annotations

from pathlib import Path

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class EmotionFeatureExtractor(BaseFeatureExtractor):
    """Extracts vocal prosody and expression signals from audio tracks."""

    module_name = "audio.emotion_features"

    def extract(self, audio_path: Path) -> list[FeatureRecord]:
        """Extract prosodic emotion features from local audio (Phase 2)."""
        raise NotImplementedError("Audio emotion feature extraction is deferred to Phase 2.")

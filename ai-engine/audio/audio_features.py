"""Acoustic and spectral audio feature extraction interface (Phase 1 foundation).

Prepared for Phase 2 Librosa feature extraction (RMS energy, MFCCs, tempo,
spectral centroid, and pitch contours).
"""

from __future__ import annotations

from pathlib import Path

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class AudioFeatureExtractor(BaseFeatureExtractor):
    """Extracts acoustic and spectral signals from local audio tracks."""

    module_name = "audio.audio_features"

    def extract(
        self,
        audio_path: Path,
        *,
        sample_rate: int = 16000,
    ) -> list[FeatureRecord]:
        """Extract Librosa acoustic features from local audio (Phase 2)."""
        raise NotImplementedError(
            "Acoustic feature extraction with Librosa is deferred to Phase 2."
        )

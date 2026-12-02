"""Speaker diarization interface (Phase 1 foundation).

Prepared for Phase 2 multi-speaker turn segmentation over local audio.
"""

from __future__ import annotations

from pathlib import Path

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class SpeakerDiarizer(BaseFeatureExtractor):
    """Segments audio tracks into speaker-attributed time intervals."""

    module_name = "audio.speaker_diarization"

    def diarize(self, audio_path: Path) -> list[FeatureRecord]:
        """Segment local audio by speaker turns (Phase 2)."""
        raise NotImplementedError("Speaker diarization is deferred to Phase 2.")

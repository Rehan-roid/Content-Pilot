"""Video container and stream metadata extraction interface (Phase 1 foundation).

Prepared for Phase 2 FFmpeg/ffprobe and OpenCV metadata inspection.
"""

from __future__ import annotations

from pathlib import Path

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class MetadataExtractor(BaseFeatureExtractor):
    """Extracts resolution, frame rate, duration, and codec metadata."""

    module_name = "video.metadata_extractor"

    def extract(self, video_path: Path) -> list[FeatureRecord]:
        """Inspect technical video metadata from a local media file (Phase 2)."""
        raise NotImplementedError("Video metadata extraction is deferred to Phase 2.")

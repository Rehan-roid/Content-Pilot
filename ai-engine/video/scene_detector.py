"""Video scene boundary detection interface (Phase 1 foundation).

Prepared for Phase 2 OpenCV/FFmpeg shot and scene-cut detection.
"""

from __future__ import annotations

from pathlib import Path

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class SceneDetector(BaseFeatureExtractor):
    """Detects shot transitions and scene cut timestamps in video files."""

    module_name = "video.scene_detector"

    def detect(
        self,
        video_path: Path,
        *,
        threshold: float = 0.3,
    ) -> list[FeatureRecord]:
        """Detect scene boundaries and cut cadence (Phase 2)."""
        raise NotImplementedError("Scene detection is deferred to Phase 2.")

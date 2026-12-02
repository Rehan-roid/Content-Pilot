"""Video frame extraction interface (Phase 1 foundation).

Prepared for Phase 2 OpenCV and FFmpeg frame sampling pipelines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class FrameExtractor(BaseFeatureExtractor):
    """Extracts representative video frames for downstream vision analysis."""

    module_name = "video.frame_extractor"

    def extract(
        self,
        video_path: Path,
        *,
        sample_fps: float = 1.0,
        output_dir: Path | None = None,
    ) -> list[FeatureRecord]:
        """Sample frames from a local video file (Phase 2)."""
        raise NotImplementedError("Frame extraction with OpenCV/FFmpeg is deferred to Phase 2.")

    def describe_capabilities(self) -> dict[str, Any]:
        """Return static Phase 1 capability metadata without running inference."""
        return {
            "module": self.module_name,
            "planned_backends": ["opencv", "ffmpeg"],
            "phase": 1,
        }

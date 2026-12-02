"""Face detection and tracking signal interface (Phase 1 foundation).

Prepared for Phase 2 face presence, framing ratio, and gaze/position signals.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class FaceTracker(BaseFeatureExtractor):
    """Detects and tracks face presence and framing across video frames."""

    module_name = "vision.face_tracking"

    def track(self, frame_paths: Sequence[Path]) -> list[FeatureRecord]:
        """Detect and track faces across sampled frames (Phase 2)."""
        raise NotImplementedError("Face tracking is deferred to Phase 2.")

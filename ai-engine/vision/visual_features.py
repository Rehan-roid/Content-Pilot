"""Low- and mid-level visual feature extraction interface (Phase 1 foundation).

Prepared for Phase 2 brightness, contrast, color entropy, and motion metrics.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class VisualFeatureExtractor(BaseFeatureExtractor):
    """Extracts frame-level visual statistics without model-specific scoring."""

    module_name = "vision.visual_features"

    def extract(self, frame_paths: Sequence[Path]) -> list[FeatureRecord]:
        """Extract visual statistics from sampled video frames (Phase 2)."""
        raise NotImplementedError("Visual feature extraction is deferred to Phase 2.")

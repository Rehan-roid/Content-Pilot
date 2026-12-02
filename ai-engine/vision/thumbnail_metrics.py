"""Thumbnail visual metrics interface (Phase 1 foundation).

Prepared for Phase 2 composition, contrast, subject prominence, and text-area
signal extraction for thumbnails.
"""

from __future__ import annotations

from pathlib import Path

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class ThumbnailMetricsExtractor(BaseFeatureExtractor):
    """Extracts measurable visual attributes from creator thumbnail images."""

    module_name = "vision.thumbnail_metrics"

    def extract(self, image_path: Path) -> list[FeatureRecord]:
        """Compute objective visual metrics for a thumbnail image (Phase 2)."""
        raise NotImplementedError("Thumbnail metrics extraction is deferred to Phase 2.")

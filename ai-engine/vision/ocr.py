"""On-screen optical character recognition (OCR) interface (Phase 1 foundation).

Prepared for Phase 2 extraction of text overlays in video frames and thumbnails.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class OCRExtractor(BaseFeatureExtractor):
    """Extracts on-screen text regions and bounding metadata from images."""

    module_name = "vision.ocr"

    def extract(self, image_paths: Sequence[Path]) -> list[FeatureRecord]:
        """Detect and recognize visible text in frames or thumbnails (Phase 2)."""
        raise NotImplementedError("OCR extraction is deferred to Phase 2.")

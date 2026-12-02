"""Visual image embedding interface (Phase 1 foundation).

Prepared for Phase 2 local CLIP embedding extraction via ``CLIPAdapter``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

if TYPE_CHECKING:
    from model_adapters.clip_adapter import CLIPAdapter

logger = get_logger(__name__)


class ImageEmbeddingExtractor(BaseFeatureExtractor):
    """Generates semantic image embeddings for sampled frames and thumbnails."""

    module_name = "vision.image_embeddings"

    def extract(
        self,
        image_paths: Sequence[Path],
        *,
        adapter: CLIPAdapter | None = None,
    ) -> list[FeatureRecord]:
        """Compute visual embeddings using a configured CLIP adapter (Phase 2)."""
        raise NotImplementedError("Image embedding extraction with CLIP is deferred to Phase 2.")

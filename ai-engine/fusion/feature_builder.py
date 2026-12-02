"""Multimodal feature builder interface (Phase 1 foundation).

Prepared for Phase 2 aggregation of normalized video, audio, vision, and text
feature records into provenance-carrying feature sets.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class FeatureBuilder(BaseFeatureExtractor):
    """Combines modality-specific feature records into a unified feature set."""

    module_name = "fusion.feature_builder"

    def build(
        self,
        records: Sequence[FeatureRecord],
        *,
        media_id: str,
    ) -> dict[str, Any]:
        """Assemble normalized, provenance-carrying feature sets (Phase 2)."""
        raise NotImplementedError("Multimodal feature building is deferred to Phase 2.")

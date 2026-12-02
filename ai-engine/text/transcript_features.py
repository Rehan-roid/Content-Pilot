"""Transcript structural and lexical feature extraction interface (Phase 1 foundation).

Prepared for Phase 2 extraction of segment counts, word density, question
markers, and opening-hook transcript signals.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class TranscriptFeatureExtractor(BaseFeatureExtractor):
    """Extracts structural signals from timestamped speech transcripts."""

    module_name = "text.transcript_features"

    def extract(self, segments: Sequence[dict[str, Any]]) -> list[FeatureRecord]:
        """Compute structural features over transcript segments (Phase 2)."""
        raise NotImplementedError("Transcript feature extraction is deferred to Phase 2.")

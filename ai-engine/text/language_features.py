"""Linguistic style and readability feature extraction interface (Phase 1 foundation).

Prepared for Phase 2 lexical diversity, readability, and phrasing signals.
"""

from __future__ import annotations

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class LanguageFeatureExtractor(BaseFeatureExtractor):
    """Extracts linguistic complexity and clarity features from text."""

    module_name = "text.language_features"

    def extract(self, text: str) -> list[FeatureRecord]:
        """Extract linguistic signals from a transcript or title (Phase 2)."""
        raise NotImplementedError("Language feature extraction is deferred to Phase 2.")

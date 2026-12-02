"""Text sentiment signal extraction interface (Phase 1 foundation).

Prepared for Phase 2 polarity and tone signal extraction over transcripts and
titles.
"""

from __future__ import annotations

from collections.abc import Sequence

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class SentimentAnalyzer(BaseFeatureExtractor):
    """Extracts sentiment polarity signals from text segments."""

    module_name = "text.sentiment"

    def analyze(self, texts: Sequence[str]) -> list[FeatureRecord]:
        """Compute sentiment signals for input text segments (Phase 2)."""
        raise NotImplementedError("Sentiment analysis is deferred to Phase 2.")

"""Topic and keyword signal extraction interface (Phase 1 foundation).

Prepared for Phase 2 local topic and keyphrase extraction from transcripts.
"""

from __future__ import annotations

from collections.abc import Sequence

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class TopicExtractor(BaseFeatureExtractor):
    """Extracts candidate topics and keyphrases from creator text."""

    module_name = "text.topic_extraction"

    def extract(
        self,
        texts: Sequence[str],
        *,
        max_topics: int = 10,
    ) -> list[FeatureRecord]:
        """Extract salient topics from input text passages (Phase 2)."""
        raise NotImplementedError("Topic extraction is deferred to Phase 2.")

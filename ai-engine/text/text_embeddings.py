"""Text semantic embedding extraction interface (Phase 1 foundation).

Prepared for Phase 2 local text embedding inference.
"""

from __future__ import annotations

from collections.abc import Sequence

from foundation import BaseFeatureExtractor, FeatureRecord, get_logger

logger = get_logger(__name__)


class TextEmbeddingExtractor(BaseFeatureExtractor):
    """Generates semantic vector representations from titles and transcripts."""

    module_name = "text.text_embeddings"

    def extract(self, texts: Sequence[str]) -> list[FeatureRecord]:
        """Encode text passages into local embeddings (Phase 2)."""
        raise NotImplementedError("Text embedding extraction is deferred to Phase 2.")

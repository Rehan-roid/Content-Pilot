"""Visual image embedding extractor using pretrained CLIP (Phase 2C).

Extracts raw pretrained ``openai/clip-vit-base-patch32`` embeddings via
``CLIPAdapter`` and emits provenance-carrying ``FeatureRecord`` instances
without interpreting embeddings as quality, virality, or retention scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from foundation import (
    BaseFeatureExtractor,
    FeatureRecord,
    get_logger,
    validate_timestamps_alignment,
)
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
        timestamps_seconds: Sequence[float] | None = None,
        normalize: bool = True,
        batch_size: int = 8,
    ) -> list[FeatureRecord]:
        """Compute pretrained CLIP image embeddings with model metadata."""
        validated_timestamps = validate_timestamps_alignment(image_paths, timestamps_seconds)
        if not image_paths:
            return []

        active_adapter = adapter or CLIPAdapter(self.settings)
        vectors = active_adapter.encode_images(
            list(image_paths),
            normalize=normalize,
            batch_size=batch_size,
        )
        meta = active_adapter.metadata()
        provenance = self.build_provenance(
            "transformers_clip",
            model_id=active_adapter.spec.model_name,
            model_version=str(meta.get("transformers_version") or active_adapter.spec.backend),
        )

        records: list[FeatureRecord] = []
        for idx, (path, vector) in enumerate(zip(image_paths, vectors, strict=True)):
            payload: dict[str, Any] = {
                "frame_index": idx,
                "image_path": str(path),
                "embedding": vector,
                "embedding_dim": len(vector),
                "normalized": normalize,
                "device": meta.get("resolved_device", active_adapter.spec.device),
            }
            if validated_timestamps is not None:
                payload["timestamp_seconds"] = validated_timestamps[idx]

            records.append(
                FeatureRecord(
                    name="image_embedding",
                    value=payload,
                    unit="vector",
                    provenance=provenance,
                )
            )

        self.logger.debug(
            "Extracted %d CLIP embeddings using '%s'",
            len(records),
            active_adapter.spec.model_name,
        )
        return records

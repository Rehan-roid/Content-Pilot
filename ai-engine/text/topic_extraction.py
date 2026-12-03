"""Topic extraction via BERTopic and ``sentence-transformers/all-MiniLM-L6-v2`` (Phase 2D).

Uses genuine pretrained sentence embeddings for BERTopic clustering and
explicitly reports insufficient/short transcripts instead of fabricating topics.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from foundation import (
    AIEngineError,
    AIEngineSettings,
    BaseFeatureExtractor,
    FeatureExtractionError,
    FeatureRecord,
    MediaInputError,
    get_logger,
    require_optional_dependency,
)
from text.text_embeddings import TextEmbeddingExtractor

logger = get_logger(__name__)

_DEFAULT_MIN_DOCUMENTS = 5
_DEFAULT_MIN_TOTAL_WORDS = 25


class TopicExtractor(BaseFeatureExtractor):
    """Extracts salient topics and keywords from sufficient transcript segments."""

    module_name = "text.topic_extraction"

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        embedding_extractor: TextEmbeddingExtractor | None = None,
        local_embedding_path: Path | None = None,
    ) -> None:
        super().__init__(settings)
        self._embedding_extractor = embedding_extractor or TextEmbeddingExtractor(
            settings=self.settings,
            local_path=local_embedding_path,
        )

    def extract(
        self,
        texts: Sequence[str],
        *,
        max_topics: int = 10,
        min_documents: int = _DEFAULT_MIN_DOCUMENTS,
        min_total_words: int = _DEFAULT_MIN_TOTAL_WORDS,
    ) -> list[FeatureRecord]:
        """Extract topics via BERTopic or report insufficient text without inventing topics."""
        if max_topics <= 0:
            raise MediaInputError(
                "max_topics must be a positive integer.",
                context={"max_topics": max_topics},
            )
        if min_documents <= 0 or min_total_words <= 0:
            raise MediaInputError(
                "min_documents and min_total_words must be positive integers.",
                context={"min_documents": min_documents, "min_total_words": min_total_words},
            )

        cleaned_docs = [t.strip() for t in texts if t and t.strip()]
        total_words = sum(len(doc.split()) for doc in cleaned_docs)

        if len(cleaned_docs) < min_documents or total_words < min_total_words:
            provenance = self.build_provenance(
                "bertopic_sufficiency_guard",
                model_id=self.settings.text_embedding_model_name,
            )
            return [
                FeatureRecord(
                    name="topic_extraction_status",
                    value={
                        "sufficient_input": False,
                        "document_count": len(cleaned_docs),
                        "total_words": total_words,
                        "min_documents_required": min_documents,
                        "min_total_words_required": min_total_words,
                        "reason": (
                            "Insufficient transcript segments/words for reliable BERTopic "
                            "topic modeling; no topics fabricated."
                        ),
                    },
                    unit=None,
                    provenance=provenance,
                )
            ]

        bertopic_mod = require_optional_dependency(
            "bertopic",
            purpose="BERTopic transcript topic extraction",
        )
        np = require_optional_dependency("numpy", purpose="BERTopic embedding matrix assembly")

        self._embedding_extractor.load()
        st_model = self._embedding_extractor.loaded_model

        embedding_records = self._embedding_extractor.extract(cleaned_docs)
        embeddings_matrix = np.asarray(
            [
                rec.value["embedding"]
                for rec in embedding_records
                if isinstance(rec.value, dict) and "embedding" in rec.value
            ],
            dtype=np.float32,
        )

        try:
            bertopic_kwargs = _build_bertopic_kwargs(
                doc_count=len(cleaned_docs),
                st_model=st_model,
                max_topics=max_topics,
            )
            topic_model = bertopic_mod.BERTopic(**bertopic_kwargs)
            topics, probs = topic_model.fit_transform(cleaned_docs, embeddings=embeddings_matrix)
            topic_info_df = topic_model.get_topic_info()
        except AIEngineError:
            raise
        except Exception as exc:
            raise FeatureExtractionError(
                "BERTopic topic modeling failed on transcript passages.",
                context={"document_count": len(cleaned_docs)},
            ) from exc

        bertopic_version = getattr(bertopic_mod, "__version__", None)
        provenance = self.build_provenance(
            "bertopic_minilm",
            model_id=self.settings.text_embedding_model_name,
            model_version=bertopic_version or "bertopic",
        )

        topic_probs = _compute_topic_confidence_by_id(topics, probs)
        topic_rows = (
            topic_info_df.to_dict(orient="records")
            if hasattr(topic_info_df, "to_dict")
            else list(topic_info_df)
        )

        records: list[FeatureRecord] = []
        extracted_count = 0
        for row in topic_rows:
            topic_id = int(row.get("Topic", -1))
            if topic_id == -1:
                continue
            raw_terms = topic_model.get_topic(topic_id) or []
            keywords = [
                {"term": str(term), "weight": round(float(weight), 6)} for term, weight in raw_terms
            ]
            confidence = topic_probs.get(topic_id)
            records.append(
                FeatureRecord(
                    name="extracted_topic",
                    value={
                        "topic_id": topic_id,
                        "name": str(row.get("Name", f"topic_{topic_id}")),
                        "document_count": int(row.get("Count", 0)),
                        "keywords": keywords,
                    },
                    confidence=confidence,
                    unit="topic",
                    provenance=provenance,
                )
            )
            extracted_count += 1
            if extracted_count >= max_topics:
                break

        records.append(
            FeatureRecord(
                name="topic_extraction_status",
                value={
                    "sufficient_input": True,
                    "document_count": len(cleaned_docs),
                    "total_words": total_words,
                    "extracted_topic_count": extracted_count,
                },
                unit=None,
                provenance=provenance,
            )
        )
        return records


def _build_bertopic_kwargs(
    *,
    doc_count: int,
    st_model: Any,
    max_topics: int,
) -> dict[str, Any]:
    """Configure BERTopic and optional UMAP/HDBSCAN safely for small document counts."""
    min_topic_size = max(2, min(10, doc_count // 2))
    kwargs: dict[str, Any] = {
        "embedding_model": st_model,
        "nr_topics": max_topics,
        "min_topic_size": min_topic_size,
        "calculate_probabilities": True,
        "verbose": False,
    }

    if importlib.util.find_spec("umap") is not None:
        umap_mod = importlib.import_module("umap")
        n_neighbors = max(2, min(15, doc_count - 1))
        n_components = max(2, min(5, doc_count - 2))
        kwargs["umap_model"] = umap_mod.UMAP(
            n_neighbors=n_neighbors,
            n_components=n_components,
            min_dist=0.0,
            metric="cosine",
            init="random" if doc_count < 8 else "spectral",
            random_state=42,
        )

    if importlib.util.find_spec("hdbscan") is not None:
        hdbscan_mod = importlib.import_module("hdbscan")
        kwargs["hdbscan_model"] = hdbscan_mod.HDBSCAN(
            min_cluster_size=min_topic_size,
            min_samples=1,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        )

    return kwargs


def _compute_topic_confidence_by_id(topics: Any, probs: Any) -> dict[int, float]:
    if probs is None:
        return {}
    buckets: dict[int, list[float]] = {}
    for idx, raw_topic in enumerate(topics):
        topic_id = int(raw_topic)
        if topic_id == -1:
            continue
        try:
            row = probs[idx]
            prob = float(max(row)) if hasattr(row, "__iter__") else float(row)
        except (IndexError, TypeError, ValueError):
            continue
        if 0.0 <= prob <= 1.0:
            buckets.setdefault(topic_id, []).append(prob)
    return {tid: round(sum(vals) / len(vals), 6) for tid, vals in buckets.items() if vals}

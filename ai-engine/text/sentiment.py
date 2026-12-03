"""Text sentiment analysis via ``cardiffnlp/twitter-roberta-base-sentiment-latest`` (Phase 2D).

Domain note:
    ``cardiffnlp/twitter-roberta-base-sentiment-latest`` (CC BY 4.0) was trained
    on social-media (Twitter/X) text and may not generalize equally to all
    long-form video transcript styles. Textual sentiment is distinct from vocal
    or prosodic emotion extracted from audio tracks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from foundation import (
    AIEngineError,
    AIEngineSettings,
    BaseFeatureExtractor,
    FeatureExtractionError,
    FeatureRecord,
    MediaInputError,
    ModelLoadError,
    get_logger,
    require_optional_dependency,
    resolve_device,
)

logger = get_logger(__name__)

_WEIGHT_FILENAMES: tuple[str, ...] = ("model.safetensors", "pytorch_model.bin")
_SOCIAL_DOMAIN_CAVEAT = (
    "Pretrained on social-media (Twitter/X) text; textual sentiment may not generalize "
    "equally across every transcript domain and is distinct from vocal emotion."
)


class SentimentAnalyzer(BaseFeatureExtractor):
    """Extracts textual sentiment polarity and probabilities using Transformers."""

    module_name = "text.sentiment"

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        model_name: str | None = None,
        local_path: Path | None = None,
    ) -> None:
        super().__init__(settings)
        self.model_name = model_name or self.settings.sentiment_model_name
        self._explicit_local_path = local_path
        self._model: Any = None
        self._tokenizer: Any = None
        self._resolved_device: str = "cpu"
        self._transformers_version: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether the pretrained RoBERTa sentiment model is loaded."""
        return self._model is not None and self._tokenizer is not None

    def unload(self) -> None:
        """Release sentiment model and tokenizer references."""
        self._model = None
        self._tokenizer = None

    @staticmethod
    def _has_hf_weights(directory: Path) -> bool:
        if not (directory / "config.json").is_file():
            return False
        return any((directory / fname).is_file() for fname in _WEIGHT_FILENAMES)

    def _resolve_model_source(self) -> tuple[str, bool]:
        local_files_only = self.settings.offline_mode or not self.settings.allow_model_download
        local_root = self._explicit_local_path or (self.settings.model_dir / "sentiment")

        if local_root.exists():
            if self._has_hf_weights(local_root):
                return str(local_root), True
            tail = self.model_name.split("/")[-1]
            slug = self.model_name.replace("/", "--")
            for candidate in (local_root / tail, local_root / slug):
                if self._has_hf_weights(candidate):
                    return str(candidate), True
            for snapshot_cfg in local_root.glob(f"models--{slug}/snapshots/*/config.json"):
                if self._has_hf_weights(snapshot_cfg.parent):
                    return str(snapshot_cfg.parent), True

        if local_files_only:
            raise ModelLoadError(
                "Local sentiment model weights were not found and automatic downloads "
                "are disabled.",
                context={
                    "model_name": self.model_name,
                    "local_path": str(local_root),
                    "official_source": f"https://huggingface.co/{self.model_name}",
                },
            )

        return self.model_name, False

    def load(self) -> None:
        """Lazy-load pretrained ``cardiffnlp/twitter-roberta-base-sentiment-latest``."""
        if self.is_loaded:
            return

        if self.settings.offline_mode and self.settings.allow_model_download:
            raise ModelLoadError(
                "Model download cannot be enabled while offline_mode is active.",
                context={"model_name": self.model_name},
            )

        device = resolve_device(self.settings.device)
        require_optional_dependency("torch", purpose="pretrained RoBERTa sentiment inference")
        transformers = require_optional_dependency(
            "transformers",
            purpose="loading cardiffnlp/twitter-roberta-base-sentiment-latest",
        )
        source, local_files_only = self._resolve_model_source()

        load_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
        if not local_files_only:
            cache_dir = self._explicit_local_path or (self.settings.model_dir / "sentiment")
            cache_dir.mkdir(parents=True, exist_ok=True)
            load_kwargs["cache_dir"] = str(cache_dir)

        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(source, **load_kwargs)
            model = transformers.AutoModelForSequenceClassification.from_pretrained(
                source, **load_kwargs
            )
            model = model.to(device)
            model.eval()
        except Exception as exc:
            raise ModelLoadError(
                "Failed to load pretrained sentiment model.",
                context={"model_name": self.model_name, "device": device},
            ) from exc

        self._tokenizer = tokenizer
        self._model = model
        self._resolved_device = device
        self._transformers_version = getattr(transformers, "__version__", None)

    def analyze(
        self,
        texts: Sequence[str],
        *,
        segment_metadata: Sequence[Mapping[str, Any]] | None = None,
        max_chunk_tokens: int = 256,
        batch_size: int = 16,
    ) -> list[FeatureRecord]:
        """Compute bounded-chunk sentiment labels and confidence probabilities."""
        if max_chunk_tokens <= 0 or max_chunk_tokens > 512:
            raise MediaInputError(
                "max_chunk_tokens must be between 1 and 512 for RoBERTa.",
                context={"max_chunk_tokens": max_chunk_tokens},
            )
        if batch_size <= 0:
            raise MediaInputError(
                "batch_size must be a positive integer.",
                context={"batch_size": batch_size},
            )
        if segment_metadata is not None and len(segment_metadata) != len(texts):
            raise MediaInputError(
                "segment_metadata length must match texts length.",
                context={"texts": len(texts), "segment_metadata": len(segment_metadata)},
            )

        indexed_items: list[tuple[int, str, Mapping[str, Any] | None]] = []
        for idx, raw_text in enumerate(texts):
            cleaned = raw_text.strip()
            if not cleaned:
                continue
            meta = segment_metadata[idx] if segment_metadata is not None else None
            indexed_items.append((idx, cleaned, meta))

        if not indexed_items:
            return []

        torch = require_optional_dependency("torch", purpose="sentiment inference")
        self.load()

        id2label = getattr(getattr(self._model, "config", None), "id2label", None) or {
            0: "negative",
            1: "neutral",
            2: "positive",
        }

        provenance = self.build_provenance(
            "transformers_roberta_sentiment",
            model_id=self.model_name,
            model_version=self._transformers_version or "transformers",
        )

        records: list[FeatureRecord] = []
        try:
            for start_i in range(0, len(indexed_items), batch_size):
                batch = indexed_items[start_i : start_i + batch_size]
                batch_texts = [item[1] for item in batch]

                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_chunk_tokens,
                    return_tensors="pt",
                )
                if self._resolved_device != "cpu":
                    encoded = {
                        k: v.to(self._resolved_device) if hasattr(v, "to") else v
                        for k, v in encoded.items()
                    }

                with torch.no_grad():
                    outputs = self._model(**encoded)
                    probs_tensor = torch.softmax(outputs.logits, dim=-1)

                probs_rows = probs_tensor.detach().cpu().tolist()
                for (orig_idx, text, seg_meta), row in zip(batch, probs_rows, strict=True):
                    scores: dict[str, float] = {}
                    best_label = "neutral"
                    best_score = -1.0
                    for class_idx, prob_val in enumerate(row):
                        label_name = str(
                            id2label.get(class_idx, id2label.get(str(class_idx), class_idx))
                        )
                        clean_prob = round(max(0.0, min(1.0, float(prob_val))), 6)
                        scores[label_name] = clean_prob
                        if clean_prob > best_score:
                            best_score = clean_prob
                            best_label = label_name

                    payload: dict[str, Any] = {
                        "segment_index": (
                            int(seg_meta["segment_index"])
                            if seg_meta and "segment_index" in seg_meta
                            else orig_idx
                        ),
                        "text_preview": text[:160],
                        "label": best_label,
                        "confidence": best_score,
                        "scores": scores,
                        "device": self._resolved_device,
                        "domain_caveat": _SOCIAL_DOMAIN_CAVEAT,
                    }
                    if seg_meta:
                        if "start_seconds" in seg_meta:
                            payload["start_seconds"] = float(seg_meta["start_seconds"])
                        if "end_seconds" in seg_meta:
                            payload["end_seconds"] = float(seg_meta["end_seconds"])

                    records.append(
                        FeatureRecord(
                            name="text_sentiment",
                            value=payload,
                            confidence=best_score,
                            unit="probability",
                            provenance=provenance,
                        )
                    )
        except AIEngineError:
            raise
        except Exception as exc:
            raise FeatureExtractionError(
                "Sentiment analysis inference failed.",
                context={"model_name": self.model_name, "text_count": len(indexed_items)},
            ) from exc

        return records

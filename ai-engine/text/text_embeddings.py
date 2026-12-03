"""Text semantic embedding extraction via ``sentence-transformers/all-MiniLM-L6-v2`` (Phase 2D).

Provides lazy local SentenceTransformer loading, CPU-first execution, offline
weight validation, and explicit handling of empty and oversized inputs without
interpreting embeddings as virality, quality, or retention scores.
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
    validate_timestamps_alignment,
)

logger = get_logger(__name__)

_DEFAULT_MAX_CHARS = 4096


class TextEmbeddingExtractor(BaseFeatureExtractor):
    """Generates semantic vector representations using ``all-MiniLM-L6-v2``."""

    module_name = "text.text_embeddings"

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        model_name: str | None = None,
        local_path: Path | None = None,
    ) -> None:
        super().__init__(settings)
        self.model_name = model_name or self.settings.text_embedding_model_name
        self._explicit_local_path = local_path
        self._model: Any = None
        self._resolved_device: str = "cpu"
        self._st_version: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether the SentenceTransformer model is currently loaded."""
        return self._model is not None

    @property
    def loaded_model(self) -> Any:
        """Return the underlying loaded SentenceTransformer instance, if loaded."""
        return self._model

    def unload(self) -> None:
        """Release the loaded SentenceTransformer model."""
        self._model = None

    @staticmethod
    def _has_local_st_weights(directory: Path) -> bool:
        if not (directory / "config.json").is_file():
            return False
        return (directory / "model.safetensors").is_file() or (
            directory / "pytorch_model.bin"
        ).is_file()

    def _resolve_model_source(self) -> tuple[str, bool]:
        local_files_only = self.settings.offline_mode or not self.settings.allow_model_download
        local_root = self._explicit_local_path or (
            self.settings.model_dir / "sentence_transformers"
        )

        if local_root.exists():
            if self._has_local_st_weights(local_root):
                return str(local_root), True
            tail = self.model_name.split("/")[-1]
            slug = self.model_name.replace("/", "--")
            slug_us = self.model_name.replace("/", "_")
            for candidate in (local_root / tail, local_root / slug, local_root / slug_us):
                if self._has_local_st_weights(candidate):
                    return str(candidate), True
            for snapshot_cfg in local_root.glob(f"models--{slug}/snapshots/*/config.json"):
                if self._has_local_st_weights(snapshot_cfg.parent):
                    return str(snapshot_cfg.parent), True

        if local_files_only:
            raise ModelLoadError(
                "Local SentenceTransformer model weights (all-MiniLM-L6-v2) were not found "
                "and automatic downloads are disabled.",
                context={
                    "model_name": self.model_name,
                    "local_path": str(local_root),
                    "official_source": f"https://huggingface.co/{self.model_name}",
                },
            )

        return self.model_name, False

    def load(self) -> None:
        """Lazy-load pretrained ``sentence-transformers/all-MiniLM-L6-v2``."""
        if self._model is not None:
            return

        if self.settings.offline_mode and self.settings.allow_model_download:
            raise ModelLoadError(
                "Model download cannot be enabled while offline_mode is active.",
                context={"model_name": self.model_name},
            )

        device = resolve_device(self.settings.device)
        st_mod = require_optional_dependency(
            "sentence_transformers",
            purpose="local text embedding generation",
        )
        source, local_files_only = self._resolve_model_source()

        init_kwargs: dict[str, Any] = {
            "device": device,
            "local_files_only": local_files_only,
        }
        if not local_files_only:
            cache_dir = self._explicit_local_path or (
                self.settings.model_dir / "sentence_transformers"
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            init_kwargs["cache_folder"] = str(cache_dir)

        try:
            self._model = st_mod.SentenceTransformer(source, **init_kwargs)
        except Exception as exc:
            raise ModelLoadError(
                "Failed to load SentenceTransformer model.",
                context={"model_name": self.model_name, "device": device},
            ) from exc

        self._resolved_device = device
        self._st_version = getattr(st_mod, "__version__", None)

    def extract(
        self,
        texts: Sequence[str],
        *,
        timestamps_seconds: Sequence[float] | None = None,
        segment_metadata: Sequence[Mapping[str, Any]] | None = None,
        normalize: bool = True,
        batch_size: int = 16,
        max_chars: int = _DEFAULT_MAX_CHARS,
    ) -> list[FeatureRecord]:
        """Encode input texts into pretrained semantic embeddings."""
        if batch_size <= 0:
            raise MediaInputError(
                "batch_size must be a positive integer.",
                context={"batch_size": batch_size},
            )
        if max_chars <= 0:
            raise MediaInputError(
                "max_chars must be a positive integer.",
                context={"max_chars": max_chars},
            )
        if segment_metadata is not None and len(segment_metadata) != len(texts):
            raise MediaInputError(
                "segment_metadata length must match texts length.",
                context={"texts": len(texts), "segment_metadata": len(segment_metadata)},
            )

        validated_ts = validate_timestamps_alignment(texts, timestamps_seconds)
        if not texts:
            return []

        prepared: list[tuple[int, str, int, bool]] = []
        for idx, raw in enumerate(texts):
            cleaned = raw.strip()
            if not cleaned:
                continue
            original_len = len(cleaned)
            was_truncated = original_len > max_chars
            bounded = cleaned[:max_chars] if was_truncated else cleaned
            prepared.append((idx, bounded, original_len, was_truncated))

        if not prepared:
            return []

        self.load()

        try:
            encoded = self._model.encode(
                [item[1] for item in prepared],
                batch_size=batch_size,
                normalize_embeddings=normalize,
                show_progress_bar=False,
            )
            vectors = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
        except AIEngineError:
            raise
        except Exception as exc:
            raise FeatureExtractionError(
                "Text embedding inference failed.",
                context={"model_name": self.model_name, "text_count": len(prepared)},
            ) from exc

        provenance = self.build_provenance(
            "sentence_transformers_minilm",
            model_id=self.model_name,
            model_version=self._st_version or "sentence-transformers",
        )

        records: list[FeatureRecord] = []
        for (orig_idx, _bounded, orig_len, was_truncated), vec in zip(
            prepared, vectors, strict=True
        ):
            float_vec = [float(val) for val in vec]
            payload: dict[str, Any] = {
                "text_index": orig_idx,
                "embedding": float_vec,
                "embedding_dim": len(float_vec),
                "normalized": normalize,
                "device": self._resolved_device,
                "original_char_length": orig_len,
                "was_truncated": was_truncated,
            }
            if validated_ts is not None:
                payload["timestamp_seconds"] = validated_ts[orig_idx]
            if segment_metadata is not None:
                meta = segment_metadata[orig_idx]
                if "start_seconds" in meta and meta["start_seconds"] is not None:
                    payload["start_seconds"] = float(meta["start_seconds"])
                if "end_seconds" in meta and meta["end_seconds"] is not None:
                    payload["end_seconds"] = float(meta["end_seconds"])
                if (
                    "timestamp_seconds" not in payload
                    and "timestamp_seconds" in meta
                    and meta["timestamp_seconds"] is not None
                ):
                    payload["timestamp_seconds"] = float(meta["timestamp_seconds"])

            records.append(
                FeatureRecord(
                    name="text_embedding",
                    value=payload,
                    unit="vector",
                    provenance=provenance,
                )
            )

        return records

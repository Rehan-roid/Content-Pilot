"""Language identification via pretrained fastText ``lid.176.bin`` (Phase 2D).

Uses the official fastText language identification weights (CC BY-SA 3.0)
without assuming English or downloading models automatically.
"""

from __future__ import annotations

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
)

logger = get_logger(__name__)

_SHORT_TEXT_CHAR_THRESHOLD = 20
_SHORT_TEXT_WORD_THRESHOLD = 5


class LanguageFeatureExtractor(BaseFeatureExtractor):
    """Detects transcript/text language using pretrained fastText ``lid.176.bin``."""

    module_name = "text.language_features"

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        local_path: Path | None = None,
    ) -> None:
        super().__init__(settings)
        self._explicit_local_path = local_path
        self._model: Any = None
        self._fasttext_version: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether the fastText language identification model is loaded."""
        return self._model is not None

    def unload(self) -> None:
        """Release the loaded fastText model reference."""
        self._model = None

    def _resolve_model_path(self) -> Path:
        filename = self.settings.fasttext_model_filename
        candidates: list[Path] = []
        if self._explicit_local_path is not None:
            if self._explicit_local_path.is_dir():
                candidates.append(self._explicit_local_path / filename)
            else:
                candidates.append(self._explicit_local_path)
        else:
            candidates.extend(
                [
                    self.settings.model_dir / "fasttext" / filename,
                    self.settings.model_dir / filename,
                ]
            )

        for candidate in candidates:
            if candidate.is_file():
                return candidate

        raise ModelLoadError(
            "Local fastText language identification file (lid.176.bin) was not found "
            "and automatic downloads are disabled.",
            context={
                "model_filename": filename,
                "searched_paths": [str(p) for p in candidates],
                "official_source": (
                    "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
                ),
            },
        )

    def load(self) -> None:
        """Lazy-load pretrained fastText ``lid.176.bin`` from local storage."""
        if self._model is not None:
            return

        if self.settings.offline_mode and self.settings.allow_model_download:
            raise ModelLoadError(
                "Model download cannot be enabled while offline_mode is active.",
                context={"model_filename": self.settings.fasttext_model_filename},
            )

        model_path = self._resolve_model_path()
        fasttext_mod = require_optional_dependency(
            "fasttext",
            purpose="fastText language identification",
        )

        try:
            self._model = fasttext_mod.load_model(str(model_path))
        except Exception as exc:
            raise ModelLoadError(
                "Failed to load local fastText lid.176.bin model.",
                context={"model_path": model_path.name},
            ) from exc

        self._fasttext_version = getattr(fasttext_mod, "__version__", None)

    def extract(
        self,
        text: str,
        *,
        top_k: int = 3,
    ) -> list[FeatureRecord]:
        """Detect language code and confidence for input text without assuming English."""
        if top_k <= 0:
            raise MediaInputError(
                "top_k must be a positive integer.",
                context={"top_k": top_k},
            )

        cleaned = " ".join(text.splitlines()).strip()
        if not cleaned:
            raise MediaInputError("Input text for language detection must not be empty.")

        self.load()

        try:
            labels, probs = self._model.predict(cleaned, k=top_k)
        except AIEngineError:
            raise
        except Exception as exc:
            raise FeatureExtractionError(
                "fastText language identification inference failed.",
                context={"char_count": len(cleaned)},
            ) from exc

        if not labels:
            raise FeatureExtractionError("fastText returned no language predictions.")

        predictions: list[dict[str, Any]] = []
        for raw_label, raw_prob in zip(labels, probs, strict=False):
            code = str(raw_label).replace("__label__", "").strip()
            prob = round(max(0.0, min(1.0, float(raw_prob))), 6)
            predictions.append({"language": code, "confidence": prob})

        primary = predictions[0]
        word_count = len(cleaned.split())
        is_short = (
            len(cleaned) < _SHORT_TEXT_CHAR_THRESHOLD or word_count < _SHORT_TEXT_WORD_THRESHOLD
        )

        provenance = self.build_provenance(
            "fasttext_language_id",
            model_id=self.settings.fasttext_model_filename,
            model_version=self._fasttext_version or "fasttext",
        )

        return [
            FeatureRecord(
                name="detected_language",
                value={
                    "language": primary["language"],
                    "confidence": primary["confidence"],
                    "top_predictions": predictions,
                    "character_count": len(cleaned),
                    "word_count": word_count,
                    "is_short_text": is_short,
                },
                confidence=float(primary["confidence"]),
                unit="language",
                provenance=provenance,
            )
        ]

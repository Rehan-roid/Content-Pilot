"""On-screen optical character recognition via PaddleOCR PP-OCRv5 (Phase 2C).

Supported PaddleOCR PP-OCRv5 languages include ``en``, ``ch``, ``fr``, ``de``,
``es``, ``pt``, ``it``, ``ja``, ``ko``, ``ru``, ``ar``, and ``latin``. Model
variants follow PaddleOCR's PP-OCRv5 detection and recognition pipelines
(``PP-OCRv5_mobile`` / ``PP-OCRv5_server``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from foundation import (
    AIEngineError,
    AIEngineSettings,
    BaseFeatureExtractor,
    FeatureExtractionError,
    FeatureRecord,
    ModelLoadError,
    get_logger,
    require_optional_dependency,
    resolve_device,
    validate_media_file,
    validate_timestamps_alignment,
)

logger = get_logger(__name__)

SUPPORTED_PP_OCRV5_LANGUAGES: tuple[str, ...] = (
    "en",
    "ch",
    "fr",
    "de",
    "es",
    "pt",
    "it",
    "ja",
    "ko",
    "ru",
    "ar",
)


class OCRExtractor(BaseFeatureExtractor):
    """Extracts on-screen text regions and confidence from frames via PaddleOCR PP-OCRv5."""

    module_name = "vision.ocr"

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        lang: str | None = None,
        local_det_dir: Path | None = None,
        local_rec_dir: Path | None = None,
    ) -> None:
        super().__init__(settings)
        self.lang = (lang or self.settings.ocr_lang).strip()
        self._local_det_dir = local_det_dir
        self._local_rec_dir = local_rec_dir
        self._ocr_pipeline: Any = None
        self._paddleocr_version: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether the PaddleOCR PP-OCRv5 pipeline has been initialized."""
        return self._ocr_pipeline is not None

    def unload(self) -> None:
        """Release the PaddleOCR pipeline instance."""
        self._ocr_pipeline = None

    def _resolve_local_model_dirs(self) -> tuple[Path | None, Path | None]:
        base_dir = self.settings.model_dir / "paddleocr"
        det_dir = self._local_det_dir or (base_dir / "det")
        rec_dir = self._local_rec_dir or (base_dir / "rec")

        det_ok = det_dir.is_dir() and any(det_dir.iterdir())
        rec_ok = rec_dir.is_dir() and any(rec_dir.iterdir())

        local_only = self.settings.offline_mode or not self.settings.allow_model_download
        if local_only and (not det_ok or not rec_ok):
            raise ModelLoadError(
                "Local PaddleOCR PP-OCRv5 detection/recognition model directories were not "
                "found and automatic downloads are disabled.",
                context={
                    "ocr_version": self.settings.ocr_version,
                    "lang": self.lang,
                    "det_dir": str(det_dir),
                    "rec_dir": str(rec_dir),
                    "official_source": "https://github.com/PaddlePaddle/PaddleOCR",
                },
            )
        return (det_dir if det_ok else None), (rec_dir if rec_ok else None)

    def load(self) -> None:
        """Lazy-load the local PaddleOCR PP-OCRv5 pipeline."""
        if self._ocr_pipeline is not None:
            return

        if self.settings.offline_mode and self.settings.allow_model_download:
            raise ModelLoadError(
                "Model download cannot be enabled while offline_mode is active.",
                context={"ocr_version": self.settings.ocr_version},
            )

        require_optional_dependency("paddle", purpose="PaddleOCR PP-OCRv5 runtime")
        paddleocr_mod = require_optional_dependency(
            "paddleocr",
            purpose="local PaddleOCR PP-OCRv5 text extraction",
        )
        det_dir, rec_dir = self._resolve_local_model_dirs()

        resolved_device = resolve_device(self.settings.device)
        paddle_device = "gpu" if resolved_device == "cuda" else "cpu"

        init_kwargs: dict[str, Any] = {
            "lang": self.lang,
            "ocr_version": self.settings.ocr_version,
            "device": paddle_device,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        }
        if det_dir is not None:
            init_kwargs["text_detection_model_dir"] = str(det_dir)
        if rec_dir is not None:
            init_kwargs["text_recognition_model_dir"] = str(rec_dir)

        try:
            self._ocr_pipeline = paddleocr_mod.PaddleOCR(**init_kwargs)
        except Exception as exc:
            raise ModelLoadError(
                "Failed to initialize PaddleOCR PP-OCRv5 pipeline.",
                context={
                    "lang": self.lang,
                    "ocr_version": self.settings.ocr_version,
                    "device": paddle_device,
                },
            ) from exc

        self._paddleocr_version = getattr(paddleocr_mod, "__version__", None)

    def extract(
        self,
        image_paths: Sequence[Path],
        *,
        timestamps_seconds: Sequence[float] | None = None,
    ) -> list[FeatureRecord]:
        """Detect and recognize visible text in frames using PaddleOCR PP-OCRv5."""
        validated_timestamps = validate_timestamps_alignment(image_paths, timestamps_seconds)
        if not image_paths:
            return []

        resolved_paths = [validate_media_file(path, label="image") for path in image_paths]
        self.load()

        provenance = self.build_provenance(
            "paddleocr_pp_ocrv5",
            model_id=f"{self.settings.ocr_version}:{self.lang}",
            model_version=self._paddleocr_version or self.settings.ocr_version,
        )

        records: list[FeatureRecord] = []
        for frame_idx, path in enumerate(resolved_paths):
            try:
                raw_results = self._ocr_pipeline.predict(str(path))
            except AIEngineError:
                raise
            except Exception as exc:
                raise FeatureExtractionError(
                    "PaddleOCR PP-OCRv5 inference failed on frame.",
                    context={"image": path.name, "frame_index": frame_idx},
                ) from exc

            parsed_items = _parse_paddleocr_results(raw_results)
            for item_idx, item in enumerate(parsed_items):
                text = item["text"].strip()
                if not text:
                    continue
                payload: dict[str, Any] = {
                    "frame_index": frame_idx,
                    "region_index": item_idx,
                    "image_path": str(path),
                    "text": text,
                    "language": self.lang,
                }
                if item.get("polygon") is not None:
                    payload["bbox_polygon"] = item["polygon"]
                if validated_timestamps is not None:
                    payload["timestamp_seconds"] = validated_timestamps[frame_idx]

                records.append(
                    FeatureRecord(
                        name="ocr_text",
                        value=payload,
                        confidence=item.get("confidence"),
                        unit="text_region",
                        provenance=provenance,
                    )
                )

        self.logger.debug(
            "Extracted %d OCR text regions from %d frames (lang=%s)",
            len(records),
            len(resolved_paths),
            self.lang,
        )
        return records


def _parse_paddleocr_results(raw_results: Any) -> list[dict[str, Any]]:
    """Normalize PaddleOCR 3.x PP-OCRv5 ``predict()`` outputs safely."""
    if not raw_results:
        return []

    items: list[dict[str, Any]] = []
    for res in raw_results:
        data = res.json if hasattr(res, "json") and isinstance(res.json, dict) else res
        if isinstance(data, dict):
            payload = data.get("res", data) if isinstance(data.get("res"), dict) else data
            texts = payload.get("rec_texts") or []
            scores = payload.get("rec_scores") or []
            polys = payload.get("rec_polys") or payload.get("dt_polys") or []

            for idx, raw_text in enumerate(texts):
                text = str(raw_text).strip()
                if not text:
                    continue
                conf: float | None = None
                if idx < len(scores) and scores[idx] is not None:
                    conf = round(max(0.0, min(1.0, float(scores[idx]))), 6)
                poly = None
                if idx < len(polys) and polys[idx] is not None:
                    raw_poly = polys[idx]
                    poly_list = raw_poly.tolist() if hasattr(raw_poly, "tolist") else raw_poly
                    poly = [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in poly_list]
                items.append({"text": text, "confidence": conf, "polygon": poly})
    return items

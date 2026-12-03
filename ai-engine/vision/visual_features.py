"""Deterministic OpenCV + NumPy visual feature extractor (Phase 2C).

Computes measurable brightness, contrast, sharpness (Laplacian variance),
RGB/HSV color distribution, color entropy, and edge density per sampled frame
without using fake or heuristic AI models.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from foundation import (
    BaseFeatureExtractor,
    FeatureRecord,
    MediaInputError,
    get_logger,
    require_optional_dependency,
    validate_media_file,
    validate_timestamps_alignment,
)

logger = get_logger(__name__)


class VisualFeatureExtractor(BaseFeatureExtractor):
    """Extracts frame-level visual statistics without model-specific scoring."""

    module_name = "vision.visual_features"

    def extract(
        self,
        frame_paths: Sequence[Path],
        *,
        timestamps_seconds: Sequence[float] | None = None,
    ) -> list[FeatureRecord]:
        """Extract measurable visual statistics from sampled video frames."""
        validated_timestamps = validate_timestamps_alignment(frame_paths, timestamps_seconds)
        if not frame_paths:
            return []

        resolved_paths = [validate_media_file(path, label="image") for path in frame_paths]
        cv2 = require_optional_dependency("cv2", purpose="visual frame statistics")
        np = require_optional_dependency("numpy", purpose="visual statistics computation")

        provenance = self.build_provenance(
            "opencv_visual_statistics",
            model_version=getattr(cv2, "__version__", None),
        )

        records: list[FeatureRecord] = []
        brightness_vals: list[float] = []
        contrast_vals: list[float] = []
        sharpness_vals: list[float] = []
        saturation_vals: list[float] = []

        for idx, path in enumerate(resolved_paths):
            image = cv2.imread(str(path))
            if image is None or getattr(image, "size", 0) == 0:
                raise MediaInputError(
                    "Failed to decode image frame for visual feature extraction.",
                    context={"image": path.name, "frame_index": idx},
                )

            height, width = int(image.shape[0]), int(image.shape[1])
            channels = int(image.shape[2]) if getattr(image, "ndim", 0) == 3 else 1

            if channels >= 3:
                bgr = image[:, :, :3]
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                mean_b, mean_g, mean_r = (float(x) for x in np.mean(bgr, axis=(0, 1)))
                std_b, std_g, std_r = (float(x) for x in np.std(bgr, axis=(0, 1)))
                saturation_mean = float(np.mean(hsv[:, :, 1])) / 255.0
                saturation_std = float(np.std(hsv[:, :, 1])) / 255.0
            else:
                gray = image
                mean_r = mean_g = mean_b = float(np.mean(gray))
                std_r = std_g = std_b = float(np.std(gray))
                saturation_mean = 0.0
                saturation_std = 0.0

            gray_norm = gray.astype(np.float32) / 255.0
            brightness_mean = float(np.mean(gray_norm))
            contrast_rms = float(np.std(gray_norm))

            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            sharpness_var = float(np.var(laplacian))

            edges = cv2.Canny(gray, 100, 200)
            edge_density = float(np.mean(edges > 0))

            hist = np.histogram(gray, bins=16, range=(0, 256))[0].astype(np.float64)
            hist_sum = float(np.sum(hist))
            entropy_bits = 0.0
            if hist_sum > 0.0:
                probs = hist[hist > 0.0] / hist_sum
                entropy_bits = float(-np.sum(probs * np.log2(probs)))

            brightness_vals.append(brightness_mean)
            contrast_vals.append(contrast_rms)
            sharpness_vals.append(sharpness_var)
            saturation_vals.append(saturation_mean)

            frame_payload: dict[str, Any] = {
                "frame_index": idx,
                "image_path": str(path),
                "width": width,
                "height": height,
                "aspect_ratio": round(width / height, 6) if height > 0 else 0.0,
                "brightness_mean": _clean_float(brightness_mean),
                "contrast_rms": _clean_float(contrast_rms),
                "sharpness_laplacian_var": _clean_float(sharpness_var),
                "edge_density": _clean_float(edge_density),
                "luminance_entropy_bits": _clean_float(entropy_bits),
                "color_distribution": {
                    "rgb_mean": [
                        _clean_float(mean_r),
                        _clean_float(mean_g),
                        _clean_float(mean_b),
                    ],
                    "rgb_std": [
                        _clean_float(std_r),
                        _clean_float(std_g),
                        _clean_float(std_b),
                    ],
                    "hsv_saturation_mean": _clean_float(saturation_mean),
                    "hsv_saturation_std": _clean_float(saturation_std),
                },
            }
            if validated_timestamps is not None:
                frame_payload["timestamp_seconds"] = validated_timestamps[idx]

            records.append(
                FeatureRecord(
                    name="visual_frame_features",
                    value=frame_payload,
                    unit="frame_stats",
                    provenance=provenance,
                )
            )

        records.append(
            FeatureRecord(
                name="visual_features_summary",
                value={
                    "frame_count": len(resolved_paths),
                    "mean_brightness": _clean_float(sum(brightness_vals) / len(brightness_vals)),
                    "mean_contrast_rms": _clean_float(sum(contrast_vals) / len(contrast_vals)),
                    "mean_sharpness_laplacian_var": _clean_float(
                        sum(sharpness_vals) / len(sharpness_vals)
                    ),
                    "mean_hsv_saturation": _clean_float(
                        sum(saturation_vals) / len(saturation_vals)
                    ),
                },
                unit=None,
                provenance=provenance,
            )
        )

        self.logger.debug("Extracted visual statistics for %d frames", len(resolved_paths))
        return records


def _clean_float(value: float) -> float:
    return round(value, 6) if math.isfinite(value) else 0.0

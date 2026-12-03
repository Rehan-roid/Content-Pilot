"""Video scene boundary detection implementation (Phase 2A).

Streams frames sequentially via OpenCV and computes normalized grayscale
mean-absolute frame differences on downsampled frames to detect scene cuts
with configurable sensitivity and minimal memory footprint.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from foundation import (
    BaseFeatureExtractor,
    FeatureRecord,
    MediaInputError,
    get_logger,
    require_optional_dependency,
    validate_media_file,
)

logger = get_logger(__name__)

_ANALYSIS_SIZE = (160, 90)


class SceneDetector(BaseFeatureExtractor):
    """Detects shot transitions and scene cut timestamps in video files."""

    module_name = "video.scene_detector"

    def detect(
        self,
        video_path: Path,
        *,
        threshold: float = 0.3,
    ) -> list[FeatureRecord]:
        """Detect scene transitions using normalized frame-difference scoring."""
        if not math.isfinite(threshold) or threshold <= 0.0 or threshold > 1.0:
            raise MediaInputError(
                "Scene detection threshold must be in the interval (0.0, 1.0].",
                context={"threshold": threshold},
            )

        resolved_path = validate_media_file(video_path, label="video")
        cv2 = require_optional_dependency("cv2", purpose="video scene detection")
        np = require_optional_dependency("numpy", purpose="scene difference computation")

        cap = cv2.VideoCapture(str(resolved_path))
        if not cap.isOpened():
            cap.release()
            raise MediaInputError(
                "Failed to open video file for scene detection.",
                context={"video": resolved_path.name},
            )

        provenance = self.build_provenance("grayscale_frame_diff")
        records: list[FeatureRecord] = []

        try:
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_idx = 0
            scene_idx = 0
            prev_gray: Any = None
            prev_timestamp = 0.0

            while True:
                ok, frame = cap.read()
                if not ok:
                    if frame_idx == 0:
                        raise MediaInputError(
                            "Video contains no decodable frames for scene detection.",
                            context={"video": resolved_path.name},
                        )
                    break

                if frame is None or getattr(frame, "size", 0) == 0:
                    raise MediaInputError(
                        "Encountered empty decoded frame during scene detection.",
                        context={"video": resolved_path.name, "frame_index": frame_idx},
                    )

                timestamp_seconds = self._resolve_timestamp(
                    cap=cap,
                    cv2=cv2,
                    frame_index=frame_idx,
                    source_fps=source_fps,
                    video_name=resolved_path.name,
                )

                gray = (
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if getattr(frame, "ndim", 0) == 3
                    else frame
                )
                resized = cv2.resize(gray, _ANALYSIS_SIZE, interpolation=cv2.INTER_AREA).astype(
                    np.float32
                )

                if prev_gray is not None:
                    diff_score = float(np.mean(np.abs(resized - prev_gray)) / 255.0)
                    diff_score = max(0.0, min(1.0, diff_score))
                    if diff_score >= threshold:
                        records.append(
                            FeatureRecord(
                                name="scene_transition",
                                value={
                                    "scene_index": scene_idx,
                                    "frame_index": frame_idx,
                                    "timestamp_seconds": round(timestamp_seconds, 6),
                                    "previous_timestamp_seconds": round(prev_timestamp, 6),
                                    "diff_score": round(diff_score, 6),
                                    "threshold": threshold,
                                },
                                unit="seconds",
                                confidence=round(diff_score, 6),
                                provenance=provenance,
                            )
                        )
                        scene_idx += 1

                prev_gray = resized
                prev_timestamp = timestamp_seconds
                frame_idx += 1
        finally:
            cap.release()

        self.logger.debug(
            "Detected %d scene transitions in '%s' (threshold=%.3f)",
            len(records),
            resolved_path.name,
            threshold,
        )
        return records

    @staticmethod
    def _resolve_timestamp(
        *,
        cap: Any,
        cv2: Any,
        frame_index: int,
        source_fps: float,
        video_name: str,
    ) -> float:
        if source_fps > 0.0 and math.isfinite(source_fps):
            return frame_index / source_fps
        if frame_index == 0:
            return 0.0
        pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        if pos_msec > 0.0 and math.isfinite(pos_msec):
            return pos_msec / 1000.0
        raise MediaInputError(
            "Unable to determine scene timestamps because video FPS is unavailable.",
            context={"video": video_name, "frame_index": frame_index},
        )

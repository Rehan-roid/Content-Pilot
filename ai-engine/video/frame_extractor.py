"""Video frame extraction implementation (Phase 2A).

Streams frames sequentially from local video files using OpenCV at a
configurable sampling FPS, preserving frame timestamps without loading the
entire video into memory.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from foundation import (
    BaseFeatureExtractor,
    FeatureExtractionError,
    FeatureRecord,
    MediaInputError,
    get_logger,
    require_optional_dependency,
    validate_media_file,
)

logger = get_logger(__name__)


class FrameExtractor(BaseFeatureExtractor):
    """Extracts representative video frames for downstream vision analysis."""

    module_name = "video.frame_extractor"

    def extract(
        self,
        video_path: Path,
        *,
        sample_fps: float = 1.0,
        output_dir: Path | None = None,
    ) -> list[FeatureRecord]:
        """Sample frames sequentially from a local video file with timestamps."""
        if not math.isfinite(sample_fps) or sample_fps <= 0.0:
            raise MediaInputError(
                "sample_fps must be a positive finite number.",
                context={"sample_fps": sample_fps},
            )

        resolved_path = validate_media_file(video_path, label="video")
        cv2 = require_optional_dependency("cv2", purpose="video frame extraction")

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(resolved_path))
        if not cap.isOpened():
            cap.release()
            raise MediaInputError(
                "Failed to open video file for frame extraction.",
                context={"video": resolved_path.name},
            )

        provenance = self.build_provenance("opencv_frame_sampling")
        records: list[FeatureRecord] = []

        try:
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            sample_interval = 1.0 / sample_fps
            next_sample_time = 0.0
            source_frame_idx = 0
            sampled_idx = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    if source_frame_idx == 0:
                        raise MediaInputError(
                            "Video contains no decodable frames.",
                            context={"video": resolved_path.name},
                        )
                    break

                if frame is None or getattr(frame, "size", 0) == 0:
                    raise MediaInputError(
                        "Encountered empty decoded frame while reading video.",
                        context={"video": resolved_path.name, "frame_index": source_frame_idx},
                    )

                timestamp_seconds = self._resolve_timestamp(
                    cap=cap,
                    cv2=cv2,
                    frame_index=source_frame_idx,
                    source_fps=source_fps,
                    video_name=resolved_path.name,
                )

                if timestamp_seconds + 1e-9 >= next_sample_time:
                    height, width = int(frame.shape[0]), int(frame.shape[1])
                    payload: dict[str, Any] = {
                        "frame_index": sampled_idx,
                        "source_frame_index": source_frame_idx,
                        "timestamp_seconds": round(timestamp_seconds, 6),
                        "width": width,
                        "height": height,
                    }
                    if output_dir is not None:
                        frame_file = output_dir / f"frame_{sampled_idx:06d}.jpg"
                        if not cv2.imwrite(str(frame_file), frame):
                            raise FeatureExtractionError(
                                "Failed to write extracted video frame to disk.",
                                context={"output_path": str(frame_file)},
                            )
                        payload["output_path"] = str(frame_file)

                    records.append(
                        FeatureRecord(
                            name="video_frame",
                            value=payload,
                            unit="frame",
                            provenance=provenance,
                        )
                    )
                    sampled_idx += 1
                    while next_sample_time <= timestamp_seconds + 1e-9:
                        next_sample_time += sample_interval

                source_frame_idx += 1
        finally:
            cap.release()

        self.logger.debug(
            "Sampled %d frames from '%s' at %.3f fps",
            len(records),
            resolved_path.name,
            sample_fps,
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
            "Unable to determine frame timestamps because video FPS is unavailable.",
            context={"video": video_name, "frame_index": frame_index},
        )

    def describe_capabilities(self) -> dict[str, Any]:
        """Return static Phase 2A capability metadata without running inference."""
        return {
            "module": self.module_name,
            "backends": ["opencv"],
            "supports_output_dir": True,
            "streaming": True,
        }

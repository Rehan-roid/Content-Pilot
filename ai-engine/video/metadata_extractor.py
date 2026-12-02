"""Video container and stream metadata extraction implementation (Phase 2A).

Uses ``ffprobe`` (when available on PATH) and OpenCV ``VideoCapture`` to
extract verified technical video properties without inventing missing values.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

from foundation import (
    BaseFeatureExtractor,
    DependencyNotAvailableError,
    FeatureRecord,
    MediaInputError,
    get_logger,
    require_optional_dependency,
    validate_media_file,
)

logger = get_logger(__name__)

_EXPECTED_METADATA_FIELDS: tuple[str, ...] = (
    "duration_seconds",
    "fps",
    "frame_count",
    "width",
    "height",
    "resolution",
    "codec",
    "has_audio",
)


class MetadataExtractor(BaseFeatureExtractor):
    """Extracts resolution, frame rate, duration, and codec metadata."""

    module_name = "video.metadata_extractor"

    def extract(self, video_path: Path) -> list[FeatureRecord]:
        """Inspect technical video metadata from a local media file."""
        resolved_path = validate_media_file(video_path, label="video")

        ffprobe_data = self._probe_with_ffprobe(resolved_path)
        cv2_data, cv2_missing = self._probe_with_opencv(resolved_path)

        if ffprobe_data is None and cv2_missing:
            raise DependencyNotAvailableError(
                "Either OpenCV ('cv2') or system 'ffprobe' is required for metadata extraction.",
                context={"package": "cv2", "purpose": "video metadata extraction"},
            )

        if ffprobe_data is None and cv2_data is None:
            raise MediaInputError(
                "Failed to read technical metadata from video file.",
                context={"video": resolved_path.name},
            )

        merged = self._merge_metadata(ffprobe_data or {}, cv2_data or {})
        if not any(
            key in merged for key in ("duration_seconds", "fps", "frame_count", "width", "height")
        ):
            raise MediaInputError(
                "No valid video stream metadata could be extracted.",
                context={"video": resolved_path.name},
            )

        method = (
            "ffprobe+opencv"
            if ffprobe_data is not None and cv2_data is not None
            else ("ffprobe" if ffprobe_data is not None else "opencv")
        )
        provenance = self.build_provenance(method)

        units: dict[str, str | None] = {
            "duration_seconds": "seconds",
            "fps": "fps",
            "frame_count": "frames",
            "width": "pixels",
            "height": "pixels",
            "resolution": "pixels",
            "codec": None,
            "has_audio": None,
        }

        records: list[FeatureRecord] = []
        available_fields: list[str] = []
        missing_fields: list[str] = []

        for field_name in _EXPECTED_METADATA_FIELDS:
            if field_name in merged:
                available_fields.append(field_name)
                records.append(
                    FeatureRecord(
                        name=field_name,
                        value=merged[field_name],
                        unit=units[field_name],
                        provenance=provenance,
                    )
                )
            else:
                missing_fields.append(field_name)

        records.append(
            FeatureRecord(
                name="video_metadata_summary",
                value={
                    "available_fields": available_fields,
                    "missing_fields": missing_fields,
                },
                unit=None,
                provenance=provenance,
            )
        )
        return records

    @staticmethod
    def _parse_rate(rate_value: Any) -> float | None:
        if not isinstance(rate_value, str) or "/" not in rate_value:
            return None
        num_str, den_str = rate_value.split("/", 1)
        try:
            num = float(num_str)
            den = float(den_str)
        except ValueError:
            return None
        if den <= 0.0:
            return None
        fps = num / den
        return fps if math.isfinite(fps) and fps > 0.0 else None

    def _probe_with_ffprobe(self, video_path: Path) -> dict[str, Any] | None:
        ffprobe_bin = shutil.which("ffprobe")
        if ffprobe_bin is None:
            return None

        cmd = [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return None

        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError:
            return None

        streams = payload.get("streams")
        if not isinstance(streams, list):
            return None

        video_stream = next(
            (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"),
            None,
        )
        if video_stream is None:
            return None

        result: dict[str, Any] = {
            "has_audio": any(
                isinstance(s, dict) and s.get("codec_type") == "audio" for s in streams
            )
        }

        width = video_stream.get("width")
        height = video_stream.get("height")
        if isinstance(width, int) and width > 0:
            result["width"] = width
        if isinstance(height, int) and height > 0:
            result["height"] = height

        codec_name = video_stream.get("codec_name")
        if isinstance(codec_name, str) and codec_name.strip() and codec_name != "unknown":
            result["codec"] = codec_name.strip()

        fps = self._parse_rate(video_stream.get("avg_frame_rate")) or self._parse_rate(
            video_stream.get("r_frame_rate")
        )
        if fps is not None:
            result["fps"] = round(fps, 6)

        nb_frames = video_stream.get("nb_frames")
        if isinstance(nb_frames, str | int):
            try:
                parsed_frames = int(nb_frames)
                if parsed_frames > 0:
                    result["frame_count"] = parsed_frames
            except ValueError:
                pass

        raw_duration = video_stream.get("duration") or (payload.get("format") or {}).get("duration")
        if isinstance(raw_duration, str | int | float):
            try:
                duration = float(raw_duration)
                if math.isfinite(duration) and duration > 0.0:
                    result["duration_seconds"] = round(duration, 6)
            except ValueError:
                pass

        return result

    @staticmethod
    def _probe_with_opencv(video_path: Path) -> tuple[dict[str, Any] | None, bool]:
        try:
            cv2 = require_optional_dependency("cv2", purpose="video metadata extraction")
        except DependencyNotAvailableError:
            return None, True

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return None, False

        try:
            result: dict[str, Any] = {}
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if math.isfinite(fps) and fps > 0.0:
                result["fps"] = round(fps, 6)

            frame_count_raw = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            if math.isfinite(frame_count_raw) and frame_count_raw > 0.0:
                result["frame_count"] = int(round(frame_count_raw))

            width_raw = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)
            if math.isfinite(width_raw) and width_raw > 0.0:
                result["width"] = int(round(width_raw))

            height_raw = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)
            if math.isfinite(height_raw) and height_raw > 0.0:
                result["height"] = int(round(height_raw))

            fourcc_raw = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            if fourcc_raw > 0:
                chars = "".join(chr((fourcc_raw >> (8 * idx)) & 0xFF) for idx in range(4))
                if chars.isprintable() and all(ch.isalnum() or ch in ("_", "-") for ch in chars):
                    result["codec"] = chars.strip()

            return (result if result else None), False
        finally:
            cap.release()

    @staticmethod
    def _merge_metadata(ffprobe_data: dict[str, Any], cv2_data: dict[str, Any]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for key in (
            "width",
            "height",
            "fps",
            "frame_count",
            "duration_seconds",
            "codec",
            "has_audio",
        ):
            if key in ffprobe_data:
                merged[key] = ffprobe_data[key]
            elif key in cv2_data:
                merged[key] = cv2_data[key]

        if "width" in merged and "height" in merged:
            merged["resolution"] = f"{merged['width']}x{merged['height']}"

        if "duration_seconds" not in merged and "frame_count" in merged and "fps" in merged:
            fps = merged["fps"]
            frame_count = merged["frame_count"]
            if fps > 0 and frame_count > 0:
                merged["duration_seconds"] = round(frame_count / fps, 6)

        return merged

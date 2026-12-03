"""Face detection and temporary IoU tracking via OpenCV YuNet (Phase 2C).

Uses the official OpenCV Zoo pretrained model ``face_detection_yunet_2023mar.onnx``
via ``cv2.FaceDetectorYN`` for local face detection and greedy Intersection-over-Union
(IoU) frame-to-frame association. Track IDs represent temporary visual tracks only,
never real-world identities, demographics, or sensitive attributes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from foundation import (
    AIEngineSettings,
    BaseFeatureExtractor,
    FeatureExtractionError,
    FeatureRecord,
    MediaInputError,
    ModelLoadError,
    get_logger,
    require_optional_dependency,
    validate_media_file,
    validate_timestamps_alignment,
)

logger = get_logger(__name__)


class FaceTracker(BaseFeatureExtractor):
    """Detects and tracks temporary face regions across sampled frames via YuNet."""

    module_name = "vision.face_tracking"

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        local_path: Path | None = None,
    ) -> None:
        super().__init__(settings)
        self._explicit_local_path = local_path
        self._detector: Any = None
        self._model_path: Path | None = None
        self._detector_params: tuple[float, float] | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether the YuNet ONNX detector has been initialized."""
        return self._detector is not None

    def unload(self) -> None:
        """Release the YuNet detector instance."""
        self._detector = None
        self._detector_params = None

    def _resolve_model_path(self) -> Path:
        filename = self.settings.yunet_model_filename
        candidates: list[Path] = []
        if self._explicit_local_path is not None:
            if self._explicit_local_path.is_dir():
                candidates.append(self._explicit_local_path / filename)
            else:
                candidates.append(self._explicit_local_path)
        else:
            candidates.extend(
                [
                    self.settings.model_dir / "yunet" / filename,
                    self.settings.model_dir / filename,
                ]
            )

        for candidate in candidates:
            if candidate.is_file():
                return candidate

        raise ModelLoadError(
            "Local OpenCV YuNet ONNX model file was not found and automatic downloads "
            "are disabled.",
            context={
                "model_filename": filename,
                "searched_paths": [str(p) for p in candidates],
                "official_source": (
                    "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet"
                ),
            },
        )

    def load(
        self,
        *,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
    ) -> None:
        """Lazy-load OpenCV YuNet ``FaceDetectorYN`` from local ONNX weights."""
        if self._detector is not None and self._detector_params == (score_threshold, nms_threshold):
            return

        if self.settings.offline_mode and self.settings.allow_model_download:
            raise ModelLoadError(
                "Model download cannot be enabled while offline_mode is active.",
                context={"model_filename": self.settings.yunet_model_filename},
            )

        model_path = self._resolve_model_path()
        cv2 = require_optional_dependency("cv2", purpose="OpenCV YuNet face detection")

        try:
            detector = cv2.FaceDetectorYN.create(
                model=str(model_path),
                config="",
                input_size=(320, 320),
                score_threshold=score_threshold,
                nms_threshold=nms_threshold,
                top_k=5000,
            )
        except Exception as exc:
            raise ModelLoadError(
                "Failed to initialize OpenCV YuNet face detector.",
                context={"model_path": model_path.name},
            ) from exc

        self._detector = detector
        self._model_path = model_path
        self._detector_params = (score_threshold, nms_threshold)

    def track(
        self,
        frame_paths: Sequence[Path],
        *,
        timestamps_seconds: Sequence[float] | None = None,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        iou_threshold: float = 0.3,
    ) -> list[FeatureRecord]:
        """Detect faces with YuNet and associate temporary tracks via IoU."""
        for name, val in (
            ("score_threshold", score_threshold),
            ("nms_threshold", nms_threshold),
            ("iou_threshold", iou_threshold),
        ):
            if not math.isfinite(val) or not (0.0 < val <= 1.0):
                raise MediaInputError(
                    f"{name} must be in the interval (0.0, 1.0].",
                    context={name: val},
                )

        validated_timestamps = validate_timestamps_alignment(frame_paths, timestamps_seconds)
        if not frame_paths:
            return []

        resolved_paths = [validate_media_file(path, label="image") for path in frame_paths]
        cv2 = require_optional_dependency("cv2", purpose="OpenCV YuNet face tracking")
        self.load(score_threshold=score_threshold, nms_threshold=nms_threshold)

        provenance = self.build_provenance(
            "opencv_yunet_iou_tracking",
            model_id=self.settings.yunet_model_filename,
            model_version=getattr(cv2, "__version__", None),
        )

        records: list[FeatureRecord] = []
        active_tracks: dict[str, tuple[float, float, float, float]] = {}
        next_track_num = 0
        frames_with_faces = 0
        total_detections = 0
        seen_track_ids: set[str] = set()

        for frame_idx, path in enumerate(resolved_paths):
            image = cv2.imread(str(path))
            if image is None or getattr(image, "size", 0) == 0:
                raise MediaInputError(
                    "Failed to decode frame image for face tracking.",
                    context={"image": path.name, "frame_index": frame_idx},
                )

            height, width = int(image.shape[0]), int(image.shape[1])
            try:
                self._detector.setInputSize((width, height))
                success, raw_faces = self._detector.detect(image)
            except Exception as exc:
                raise FeatureExtractionError(
                    "YuNet face detection failed on frame.",
                    context={"image": path.name, "frame_index": frame_idx},
                ) from exc

            detections: list[tuple[tuple[float, float, float, float], float]] = []
            if success and raw_faces is not None and len(raw_faces) > 0:
                for face in raw_faces:
                    x, y, w, h = (float(face[0]), float(face[1]), float(face[2]), float(face[3]))
                    if w <= 0.0 or h <= 0.0:
                        continue
                    conf = max(0.0, min(1.0, float(face[-1])))
                    detections.append(((x, y, w, h), conf))

            if detections:
                frames_with_faces += 1

            assigned_tracks = _associate_iou_tracks(
                detections=[box for box, _ in detections],
                previous_tracks=active_tracks,
                iou_threshold=iou_threshold,
                next_track_num=next_track_num,
            )
            next_track_num = assigned_tracks["next_track_num"]
            track_ids: list[str] = assigned_tracks["track_ids"]

            new_active: dict[str, tuple[float, float, float, float]] = {}
            frame_area = float(width * height) if width > 0 and height > 0 else 1.0

            for det_idx, ((box, conf), track_id) in enumerate(
                zip(detections, track_ids, strict=True)
            ):
                x, y, w, h = box
                new_active[track_id] = box
                seen_track_ids.add(track_id)
                total_detections += 1

                payload: dict[str, Any] = {
                    "frame_index": frame_idx,
                    "detection_index": det_idx,
                    "track_id": track_id,
                    "image_path": str(path),
                    "bbox_xywh": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    "bbox_norm_xywh": [
                        round(x / width, 6) if width > 0 else 0.0,
                        round(y / height, 6) if height > 0 else 0.0,
                        round(w / width, 6) if width > 0 else 0.0,
                        round(h / height, 6) if height > 0 else 0.0,
                    ],
                    "face_area_ratio": round(min(1.0, (w * h) / frame_area), 6),
                }
                if validated_timestamps is not None:
                    payload["timestamp_seconds"] = validated_timestamps[frame_idx]

                records.append(
                    FeatureRecord(
                        name="face_detection",
                        value=payload,
                        unit="detection",
                        confidence=round(conf, 6),
                        provenance=provenance,
                    )
                )

            active_tracks = new_active

        records.append(
            FeatureRecord(
                name="face_tracking_summary",
                value={
                    "frame_count": len(resolved_paths),
                    "frames_with_faces": frames_with_faces,
                    "total_detections": total_detections,
                    "unique_temporary_tracks": len(seen_track_ids),
                    "iou_threshold": iou_threshold,
                },
                unit=None,
                provenance=provenance,
            )
        )

        self.logger.debug(
            "Tracked %d face detections across %d frames (%d unique temporary tracks)",
            total_detections,
            len(resolved_paths),
            len(seen_track_ids),
        )
        return records


def _compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax + aw, bx + bw)
    inter_y2 = min(ay + ah, by + bh)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    union_area = (aw * ah) + (bw * bh) - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def _associate_iou_tracks(
    *,
    detections: list[tuple[float, float, float, float]],
    previous_tracks: dict[str, tuple[float, float, float, float]],
    iou_threshold: float,
    next_track_num: int,
) -> dict[str, Any]:
    if not detections:
        return {"track_ids": [], "next_track_num": next_track_num}

    candidates: list[tuple[float, int, str]] = []
    for det_idx, det_box in enumerate(detections):
        for track_id, prev_box in previous_tracks.items():
            iou = _compute_iou(det_box, prev_box)
            if iou >= iou_threshold:
                candidates.append((iou, det_idx, track_id))

    candidates.sort(key=lambda item: item[0], reverse=True)
    assigned_det: dict[int, str] = {}
    used_tracks: set[str] = set()

    for _iou, det_idx, track_id in candidates:
        if det_idx in assigned_det or track_id in used_tracks:
            continue
        assigned_det[det_idx] = track_id
        used_tracks.add(track_id)

    track_ids: list[str] = []
    for det_idx in range(len(detections)):
        if det_idx in assigned_det:
            track_ids.append(assigned_det[det_idx])
        else:
            track_id = f"track_{next_track_num}"
            next_track_num += 1
            track_ids.append(track_id)

    return {"track_ids": track_ids, "next_track_num": next_track_num}

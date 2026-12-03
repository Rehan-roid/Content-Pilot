"""Integration adapter connecting CreatorPilot's M1 AI Engine (`ai-engine/`) to M3 backend."""

from __future__ import annotations

import importlib
import io
import logging
import math
import re
import sys
import tempfile
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import Settings, get_settings
from app.core.errors import AppError, BadRequestError
from app.services.ports import (
    ScriptFeatureSummary,
    ThumbnailFeatureSummary,
    VideoFeatureSummary,
)

logger = logging.getLogger(__name__)

_GREETING_FLUFF_RE = re.compile(
    r"^(hey\s+guys|hello\s+everyone|welcome\s+back|hi\s+friends|what'?s\s+up|"
    r"namaste|doston|aaj\s+ki\s+video)",
    re.IGNORECASE,
)

_WINDOW_SECONDS = 5


class FeatureExtractionUnavailableError(AppError):
    """Raised when core M1 feature extraction dependencies or runtime cannot run."""

    def __init__(
        self,
        detail: str,
        *,
        title: str = "Feature extraction unavailable",
        code: str = "feature_extraction_unavailable",
    ) -> None:
        super().__init__(detail, status_code=503, title=title, code=code)


def _locate_ai_engine_root() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    ai_engine_root = repo_root / "ai-engine"
    if not ai_engine_root.is_dir():
        raise FeatureExtractionUnavailableError(
            "M1 AI engine directory ('ai-engine/') was not found.",
            code="ai_engine_missing",
        )
    return ai_engine_root


def _import_m1_modules() -> dict[str, Any]:
    """Import M1 `ai-engine/` modules, adding `ai-engine/` to sys.path only if needed."""
    try:
        foundation = importlib.import_module("foundation")
    except ModuleNotFoundError:
        ai_engine_root = str(_locate_ai_engine_root())
        if ai_engine_root not in sys.path:
            sys.path.insert(0, ai_engine_root)
        foundation = importlib.import_module("foundation")

    if not hasattr(foundation, "AIEngineSettings") or not hasattr(foundation, "FeatureRecord"):
        raise FeatureExtractionUnavailableError(
            "Imported 'foundation' module does not match M1 AI Engine contracts.",
            code="ai_engine_contract_mismatch",
        )

    return {
        "foundation": foundation,
        "feature_builder": importlib.import_module("fusion.feature_builder"),
        "timestamp_alignment": importlib.import_module("fusion.timestamp_alignment"),
        "metadata_extractor": importlib.import_module("video.metadata_extractor"),
        "scene_detector": importlib.import_module("video.scene_detector"),
        "frame_extractor": importlib.import_module("video.frame_extractor"),
        "visual_features": importlib.import_module("vision.visual_features"),
        "image_embeddings": importlib.import_module("vision.image_embeddings"),
        "face_tracking": importlib.import_module("vision.face_tracking"),
        "ocr": importlib.import_module("vision.ocr"),
        "transcription": importlib.import_module("audio.transcription"),
    }


class M1FeatureExtractor:
    """Adapter exposing M1's real multimodal `FeatureBuilder` via M3's `FeatureExtractorPort`."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._backend_settings = settings or get_settings()
        self._lock = threading.Lock()
        self._m1: dict[str, Any] | None = None
        self._ai_settings: Any = None
        self._builder: Any = None

    def _ensure_initialized(self) -> tuple[dict[str, Any], Any, Any]:
        with self._lock:
            if self._m1 is None:
                self._m1 = _import_m1_modules()
                foundation = self._m1["foundation"]
                self._ai_settings = foundation.AIEngineSettings(
                    app_env=(
                        self._backend_settings.app_env
                        if self._backend_settings.app_env in {"development", "test", "production"}
                        else "development"
                    ),
                    model_dir=self._backend_settings.model_dir,
                    data_dir=self._backend_settings.data_dir,
                    device="cpu",
                    allow_model_download=False,
                    offline_mode=True,
                )
                self._builder = self._m1["feature_builder"].FeatureBuilder(self._ai_settings)
            return self._m1, self._ai_settings, self._builder

    def _translate_m1_error(self, exc: Exception, *, default_msg: str) -> AppError:
        m1, _, _ = self._ensure_initialized()
        foundation = m1["foundation"]
        if isinstance(exc, foundation.MediaInputError):
            return BadRequestError(
                str(exc),
                title="Unreadable media",
                code="invalid_media",
            )
        if isinstance(exc, (foundation.DependencyNotAvailableError, foundation.ModelLoadError)):
            return FeatureExtractionUnavailableError(
                str(exc),
                code=getattr(exc, "code", "feature_extraction_unavailable").lower(),
            )
        return FeatureExtractionUnavailableError(
            f"{default_msg}: {exc}",
            code="feature_extraction_failed",
        )

    @staticmethod
    def _run_optional_stage(
        stage_name: str,
        fn: Callable[[], list[Any]],
        *,
        m1_foundation: Any,
        status_map: dict[str, dict[str, Any]],
        unavailable: list[dict[str, Any]],
    ) -> list[Any]:
        try:
            records = fn()
            status_map[stage_name] = {
                "status": "available",
                "record_count": len(records),
            }
            return records
        except (
            m1_foundation.DependencyNotAvailableError,
            m1_foundation.ModelLoadError,
        ) as exc:
            entry = {
                "stage": stage_name,
                "status": "unavailable",
                "code": getattr(exc, "code", "UNAVAILABLE"),
                "reason": str(exc),
                "context": getattr(exc, "context", {}),
            }
            status_map[stage_name] = entry
            unavailable.append(entry)
            logger.info("M1 optional stage '%s' unavailable: %s", stage_name, exc)
            return []
        except m1_foundation.MediaInputError as exc:
            entry = {
                "stage": stage_name,
                "status": "unavailable",
                "code": getattr(exc, "code", "MEDIA_INPUT_ERROR"),
                "reason": str(exc),
                "context": getattr(exc, "context", {}),
            }
            status_map[stage_name] = entry
            unavailable.append(entry)
            logger.info("M1 optional stage '%s' skipped for input: %s", stage_name, exc)
            return []

    def extract_video_with_bundle(
        self,
        video_path: str,
        *,
        title: str | None,
        niche: str,
        media_id: str | None = None,
    ) -> tuple[VideoFeatureSummary, dict[str, Any]]:
        """Run M1 multimodal extraction and return `(VideoFeatureSummary, m1_bundle)`."""
        path = Path(video_path)
        if not path.exists() or path.stat().st_size == 0:
            raise BadRequestError(
                "Choose a non-empty video file first.",
                title="Empty video file",
                code="empty_video",
            )

        m1, ai_settings, builder = self._ensure_initialized()
        foundation = m1["foundation"]

        try:
            resolved_video = foundation.validate_media_file(path, label="video")
            metadata_records = (
                m1["metadata_extractor"].MetadataExtractor(ai_settings).extract(resolved_video)
            )
            scene_records = (
                m1["scene_detector"]
                .SceneDetector(ai_settings)
                .detect(
                    resolved_video,
                    threshold=0.3,
                )
            )
        except foundation.AIEngineError as exc:
            raise self._translate_m1_error(
                exc,
                default_msg="Failed to extract core video metadata or scenes",
            ) from exc

        extraction_status: dict[str, dict[str, Any]] = {
            "video_metadata": {"status": "available", "record_count": len(metadata_records)},
            "scene_detection": {"status": "available", "record_count": len(scene_records)},
        }
        unavailable_features: list[dict[str, Any]] = []

        frame_records: list[Any] = []
        visual_stat_records: list[Any] = []
        image_emb_records: list[Any] = []
        face_records: list[Any] = []
        ocr_records: list[Any] = []

        with tempfile.TemporaryDirectory(prefix="m1_frames_") as tmp_frame_dir:
            try:
                frame_records = (
                    m1["frame_extractor"]
                    .FrameExtractor(ai_settings)
                    .extract(
                        resolved_video,
                        sample_fps=1.0,
                        output_dir=Path(tmp_frame_dir),
                    )
                )
            except foundation.AIEngineError as exc:
                raise self._translate_m1_error(
                    exc,
                    default_msg="Failed to extract video frames",
                ) from exc

            extraction_status["frame_extraction"] = {
                "status": "available",
                "record_count": len(frame_records),
            }
            frame_paths, frame_timestamps = m1["feature_builder"]._collect_frame_inputs(
                frame_records
            )

            if frame_paths:
                try:
                    visual_stat_records = (
                        m1["visual_features"]
                        .VisualFeatureExtractor(ai_settings)
                        .extract(frame_paths, timestamps_seconds=frame_timestamps)
                    )
                    extraction_status["visual_features"] = {
                        "status": "available",
                        "record_count": len(visual_stat_records),
                    }
                except foundation.AIEngineError as exc:
                    raise self._translate_m1_error(
                        exc,
                        default_msg="Failed to extract visual frame statistics",
                    ) from exc

                image_emb_records = self._run_optional_stage(
                    "image_embeddings",
                    lambda: (
                        m1["image_embeddings"]
                        .ImageEmbeddingExtractor(ai_settings)
                        .extract(frame_paths, timestamps_seconds=frame_timestamps)
                    ),
                    m1_foundation=foundation,
                    status_map=extraction_status,
                    unavailable=unavailable_features,
                )
                face_records = self._run_optional_stage(
                    "face_tracking",
                    lambda: (
                        m1["face_tracking"]
                        .FaceTracker(ai_settings)
                        .track(frame_paths, timestamps_seconds=frame_timestamps)
                    ),
                    m1_foundation=foundation,
                    status_map=extraction_status,
                    unavailable=unavailable_features,
                )
                ocr_records = self._run_optional_stage(
                    "ocr",
                    lambda: (
                        m1["ocr"]
                        .OCRExtractor(ai_settings)
                        .extract(frame_paths, timestamps_seconds=frame_timestamps)
                    ),
                    m1_foundation=foundation,
                    status_map=extraction_status,
                    unavailable=unavailable_features,
                )

            strip_paths = m1["feature_builder"]._strip_ephemeral_frame_paths
            frame_records = strip_paths(frame_records)
            visual_stat_records = strip_paths(visual_stat_records)
            image_emb_records = strip_paths(image_emb_records)
            face_records = strip_paths(face_records)
            ocr_records = strip_paths(ocr_records)

        metadata_map = {rec.name: rec.value for rec in metadata_records}
        has_audio = bool(metadata_map.get("has_audio", False))

        transcript_records: list[Any] = []
        audio_intel_records: list[Any] = []

        if has_audio or "has_audio" not in metadata_map:
            with tempfile.TemporaryDirectory(prefix="m1_audio_") as tmp_audio_dir:
                wav_target = Path(tmp_audio_dir) / f"{resolved_video.stem}.wav"
                extracted_wav_list = self._run_optional_stage(
                    "audio_extraction",
                    lambda: [
                        m1["transcription"].extract_audio_from_video(resolved_video, wav_target)
                    ],
                    m1_foundation=foundation,
                    status_map=extraction_status,
                    unavailable=unavailable_features,
                )
                if extracted_wav_list:
                    extracted_wav = extracted_wav_list[0]
                    transcript_records = self._run_optional_stage(
                        "transcription",
                        lambda: (
                            m1["transcription"]
                            .AudioTranscriber(ai_settings)
                            .transcribe(extracted_wav)
                        ),
                        m1_foundation=foundation,
                        status_map=extraction_status,
                        unavailable=unavailable_features,
                    )
                    audio_intel_records = self._run_optional_stage(
                        "audio_intelligence",
                        lambda: builder._extract_audio_intelligence_records(
                            extracted_wav,
                            transcript_records=transcript_records,
                        ),
                        m1_foundation=foundation,
                        status_map=extraction_status,
                        unavailable=unavailable_features,
                    )
        else:
            for stage in ("audio_extraction", "transcription", "audio_intelligence"):
                no_audio_entry: dict[str, Any] = {
                    "stage": stage,
                    "status": "unavailable",
                    "code": "NO_AUDIO_STREAM",
                    "reason": "Video metadata reports no audio stream.",
                    "context": {},
                }
                extraction_status[stage] = no_audio_entry
                unavailable_features.append(no_audio_entry)

        nlp_records: list[Any] = []
        if transcript_records or ocr_records:
            nlp_records = self._run_optional_stage(
                "nlp_intelligence",
                lambda: builder._extract_nlp_intelligence_records(
                    transcript_records,
                    ocr_records=[rec for rec in ocr_records if rec.name == "ocr_text"],
                ),
                m1_foundation=foundation,
                status_map=extraction_status,
                unavailable=unavailable_features,
            )
        else:
            entry = {
                "stage": "nlp_intelligence",
                "status": "unavailable",
                "code": "NO_TEXT_INPUT",
                "reason": "No transcript or OCR text records were available for NLP extraction.",
                "context": {},
            }
            extraction_status["nlp_intelligence"] = entry
            unavailable_features.append(entry)

        all_records: list[Any] = [
            *metadata_records,
            *frame_records,
            *scene_records,
            *transcript_records,
            *audio_intel_records,
            *visual_stat_records,
            *image_emb_records,
            *face_records,
            *ocr_records,
            *nlp_records,
        ]

        aligned_records = (
            m1["timestamp_alignment"]
            .TimestampAligner(ai_settings)
            .align(all_records, window_seconds=float(_WINDOW_SECONDS))
        )
        all_records.extend(aligned_records)
        extraction_status["timestamp_alignment"] = {
            "status": "available",
            "record_count": len(aligned_records),
            "window_seconds": _WINDOW_SECONDS,
        }

        resolved_media_id = (media_id or resolved_video.stem).strip() or "uploaded-video"
        bundle = builder.build(all_records, media_id=resolved_media_id)
        bundle["extraction_status"] = extraction_status
        bundle["unavailable_features"] = unavailable_features
        bundle["adapter_provenance"] = {
            "adapter": "backend.app.features.m1_adapter.M1FeatureExtractor",
            "ai_engine_schema_version": bundle.get("schema_version"),
            "integrated_at": datetime.now(UTC).isoformat(),
            "title": title,
            "niche": niche,
        }

        summary = self._bundle_to_video_summary(bundle, title=title, niche=niche)
        return summary, bundle

    def _bundle_to_video_summary(
        self,
        bundle: dict[str, Any],
        *,
        title: str | None,
        niche: str,
    ) -> VideoFeatureSummary:
        metadata = bundle.get("metadata") or {}
        width = int(metadata.get("width") or 0)
        height = int(metadata.get("height") or 0)
        fps = float(metadata.get("fps") or 0.0)
        duration = float(metadata.get("duration_seconds") or 0.0)

        if duration <= 0.0:
            frame_count = float(metadata.get("frame_count") or 0.0)
            if frame_count > 0.0 and fps > 0.0:
                duration = frame_count / fps

        if (width <= 0 or height <= 0) and bundle.get("frames"):
            first_frame = bundle["frames"][0]
            width = width or int(first_frame.get("width") or 0)
            height = height or int(first_frame.get("height") or 0)

        if duration <= 0.0 or (width <= 0 and height <= 0):
            raise BadRequestError(
                "We couldn't read valid duration or dimensions from that video file.",
                title="Unreadable video",
                code="invalid_video",
            )

        if fps <= 0.0:
            fps = 24.0

        has_audio = bool(metadata.get("has_audio", False))
        visual_frames = (bundle.get("visual_features") or {}).get("frames") or []
        scenes = bundle.get("scenes") or []
        visual_motion_windows = _compute_visual_motion_windows(
            visual_frames,
            scenes,
            duration=duration,
            window_seconds=_WINDOW_SECONDS,
        )

        audio_rms_windows = _compute_audio_windows_from_bundle(
            bundle,
            duration=duration,
            window_seconds=_WINDOW_SECONDS,
        )

        pacing = bundle.get("pacing") or {}
        noise_quality = bundle.get("noise_quality") or {}
        if "speech_ratio" in pacing:
            silence_ratio = round(max(0.0, min(1.0, 1.0 - float(pacing["speech_ratio"]))), 3)
        elif (noise_quality.get("noise_quality_summary") or {}).get("is_silent") is True:
            silence_ratio = 1.0
        else:
            silence_ratio = 0.0

        static_stretches = _compute_static_stretches(
            visual_motion_windows,
            duration=duration,
            window_seconds=_WINDOW_SECONDS,
        )

        peak_windows = _compute_peak_windows(
            visual_motion_windows,
            audio_rms_windows,
            duration=duration,
            window_seconds=_WINDOW_SECONDS,
        )

        return VideoFeatureSummary(
            duration_seconds=round(duration, 2),
            width=width,
            height=height,
            fps=round(fps, 2),
            has_audio=has_audio,
            window_seconds=_WINDOW_SECONDS,
            audio_rms_windows=audio_rms_windows,
            visual_motion_windows=visual_motion_windows,
            silence_ratio=silence_ratio,
            static_stretch_windows=static_stretches,
            peak_windows=peak_windows,
            title=title,
            niche=niche,
        )

    def extract_video_features(
        self,
        video_path: str,
        *,
        title: str | None,
        niche: str,
    ) -> VideoFeatureSummary:
        summary, _ = self.extract_video_with_bundle(
            video_path,
            title=title,
            niche=niche,
        )
        return summary

    def extract_script_features(
        self,
        script: str,
        *,
        title: str | None,
        niche: str,
    ) -> ScriptFeatureSummary:
        cleaned = script.strip()
        if not cleaned:
            raise BadRequestError(
                "Paste your script first.",
                title="Empty script",
                code="empty_script",
            )

        words = re.findall(r"\b[\w']+\b", cleaned)
        word_count = len(words)
        estimated_duration = max(20.0, round(word_count / 2.3, 1))
        sentences = [s.strip() for s in re.split(r"[.!?]+", cleaned) if s.strip()]
        sentence_count = max(1, len(sentences))

        # Opportunistically invoke M1 NLP pipeline when optional NLP weights are present.
        m1, _, builder = self._ensure_initialized()
        foundation = m1["foundation"]
        try:
            builder.process_nlp(
                [
                    {
                        "segment_index": 0,
                        "start_seconds": 0.0,
                        "end_seconds": estimated_duration,
                        "text": cleaned,
                    }
                ],
                media_id="script-analysis",
            )
        except (
            foundation.DependencyNotAvailableError,
            foundation.ModelLoadError,
        ) as exc:
            logger.debug("Optional M1 NLP models unavailable for script analysis: %s", exc)

        first_two = " ".join(sentences[:2])
        has_greeting_fluff = bool(_GREETING_FLUFF_RE.search(first_two))
        has_early_hook = (
            "?" in first_two
            or bool(re.search(r"\b\d+\b", first_two))
            or any(
                kw in first_two.lower()
                for kw in (
                    "why",
                    "how",
                    "secret",
                    "never",
                    "mistake",
                    "nobody",
                    "truth",
                    "actually",
                )
            )
        )

        if title and title.strip():
            title_words = {w.lower() for w in re.findall(r"\b\w{3,}\b", title)}
            script_words = {w.lower() for w in words if len(w) >= 3}
            title_overlap = (
                len(title_words & script_words) / len(title_words) if title_words else 0.5
            )
        else:
            title_overlap = 0.65

        lower_words = [w.lower() for w in words]
        trigrams = [tuple(lower_words[i : i + 3]) for i in range(max(0, len(lower_words) - 2))]
        if trigrams:
            unique_ratio = len(set(trigrams)) / len(trigrams)
            repetition_ratio = round(max(0.0, 1.0 - unique_ratio), 3)
        else:
            repetition_ratio = 0.0

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
        if len(paragraphs) <= 1:
            quarter = max(1, len(sentences) // 4)
            section_counts = [
                sum(len(s.split()) for s in sentences[i : i + quarter])
                for i in range(0, len(sentences), quarter)
            ][:4]
        else:
            section_counts = [len(p.split()) for p in paragraphs]

        tail = " ".join(sentences[-max(1, len(sentences) // 4) :]).lower()
        payoff_cues = (
            "result",
            "lesson",
            "takeaway",
            "subscribe",
            "next",
            "so ",
            "finally",
            "that's why",
        )
        payoff_in_last_quarter = any(cue in tail for cue in payoff_cues)

        return ScriptFeatureSummary(
            word_count=word_count,
            estimated_duration_s=estimated_duration,
            sentence_count=sentence_count,
            has_early_hook=has_early_hook,
            has_greeting_fluff=has_greeting_fluff,
            title_overlap_ratio=round(title_overlap, 3),
            repetition_ratio=repetition_ratio,
            section_word_counts=section_counts or [word_count],
            hook_excerpt=first_two[:180],
            payoff_in_last_quarter=payoff_in_last_quarter,
            title=title,
            niche=niche,
        )

    def extract_thumbnail_features(
        self,
        image_bytes: bytes,
        *,
        title: str | None,
    ) -> ThumbnailFeatureSummary:
        if not image_bytes:
            raise BadRequestError(
                "Choose a thumbnail image first.",
                title="Empty image",
                code="empty_image",
            )
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                rgb = img.convert("RGB")
                width, height = rgb.size
                arr = np.asarray(rgb, dtype=np.uint8)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise BadRequestError(
                "We couldn't read that image. Try a PNG, JPEG, or WebP file.",
                title="Unreadable image",
                code="invalid_image",
            ) from exc

        if width < 64 or height < 64:
            raise BadRequestError(
                "That image is too small for a thumbnail. Upload at least 320x180 pixels.",
                title="Image too small",
                code="image_too_small",
            )

        # Run M1 VisualFeatureExtractor on the thumbnail image (note M1's
        # ThumbnailMetricsExtractor is explicitly deferred in Phase 2).
        m1, ai_settings, _ = self._ensure_initialized()
        with tempfile.TemporaryDirectory(prefix="m1_thumb_") as tmp_dir:
            thumb_path = Path(tmp_dir) / "thumbnail.png"
            Image.fromarray(arr).save(thumb_path, format="PNG")
            m1["visual_features"].VisualFeatureExtractor(ai_settings).extract([thumb_path])

        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        p5, p95 = np.percentile(gray, [5, 95])
        contrast_spread = float((p95 - p5) / 255.0)

        mean_luma = float(np.mean(gray) / 255.0)
        light_bg_contrast = float(abs(1.0 - mean_luma) * 0.7 + contrast_spread * 0.3)
        dark_bg_contrast = float(abs(mean_luma - 0.06) * 0.7 + contrast_spread * 0.3)

        lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
        h, w = gray.shape
        cy0, cy1 = int(h * 0.2), int(h * 0.8)
        cx0, cx1 = int(w * 0.2), int(w * 0.8)
        center_sharpness = float(np.mean(lap[cy0:cy1, cx0:cx1]))
        global_sharpness = max(1e-3, float(np.mean(lap)))
        center_focus_ratio = min(2.0, center_sharpness / global_sharpness)

        tiny = cv2.resize(gray, (168, 94), interpolation=cv2.INTER_AREA)
        tiny_edges = cv2.Canny(tiny, 80, 180)
        tiny_edge_density = float(np.mean(tiny_edges > 0))
        tiny_contrast = float(np.std(tiny) / 128.0)
        clutter_penalty = max(0.0, tiny_edge_density - 0.24) * 1.8
        small_readability_score = max(
            0.0,
            min(1.0, (tiny_contrast * 0.65 + min(tiny_edge_density * 3.0, 0.5)) - clutter_penalty),
        )

        br = gray[int(h * 0.75) :, int(w * 0.72) :]
        br_edges = cv2.Canny(br, 70, 160)
        bottom_right_clutter = float(np.mean(br_edges > 0))

        face_count = 0
        max_face_area_ratio = 0.0
        cv2_data = getattr(cv2, "data", None)
        cascade_base = getattr(cv2_data, "haarcascades", None) if cv2_data is not None else None
        cascade_path = (
            Path(cascade_base) / "haarcascade_frontalface_default.xml" if cascade_base else None
        )
        if cascade_path is not None and cascade_path.exists():
            detector = cv2.CascadeClassifier(str(cascade_path))
            scaled_w = min(640, w)
            scale = scaled_w / float(w)
            scaled_gray = cv2.resize(gray, (scaled_w, max(1, int(h * scale))))
            faces = detector.detectMultiScale(
                scaled_gray,
                scaleFactor=1.15,
                minNeighbors=4,
                minSize=(24, 24),
            )
            face_count = len(faces)
            if face_count > 0:
                img_area = float(scaled_gray.shape[0] * scaled_gray.shape[1])
                max_face_area_ratio = max(float(fw * fh) / img_area for (_, _, fw, fh) in faces)

        high_contrast_mask = ((gray > 220) | (gray < 35)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            cv2.Canny(high_contrast_mask, 50, 150),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        small_glyphs = [
            c
            for c in contours
            if 12 <= cv2.boundingRect(c)[2] <= w * 0.35 and 10 <= cv2.boundingRect(c)[3] <= h * 0.28
        ]
        text_edge_density = float(np.mean(high_contrast_mask > 0))
        estimated_word_load = min(12, max(0, round(len(small_glyphs) / 5.0)))

        return ThumbnailFeatureSummary(
            width=width,
            height=height,
            aspect_ratio=round(width / max(1, height), 2),
            contrast_spread=round(contrast_spread, 3),
            light_bg_contrast=round(light_bg_contrast, 3),
            dark_bg_contrast=round(dark_bg_contrast, 3),
            center_focus_ratio=round(center_focus_ratio, 3),
            small_readability_score=round(small_readability_score, 3),
            bottom_right_clutter=round(bottom_right_clutter, 3),
            face_count=face_count,
            max_face_area_ratio=round(max_face_area_ratio, 3),
            text_edge_density=round(text_edge_density, 3),
            estimated_word_load=estimated_word_load,
            title=title,
        )


def _compute_visual_motion_windows(
    visual_frames: list[dict[str, Any]],
    scenes: list[dict[str, Any]],
    *,
    duration: float,
    window_seconds: int,
) -> list[float]:
    if not visual_frames:
        return []

    num_windows = max(1, int(math.ceil(duration / window_seconds)))
    window_deltas: list[list[float]] = [[] for _ in range(num_windows)]

    prev_frame: dict[str, Any] | None = None
    for frame in visual_frames:
        ts = float(frame.get("timestamp_seconds") or 0.0)
        win_idx = min(num_windows - 1, max(0, int(ts // window_seconds)))
        if prev_frame is not None:
            b_diff = abs(
                float(frame.get("brightness_mean") or 0.0)
                - float(prev_frame.get("brightness_mean") or 0.0)
            )
            e_diff = abs(
                float(frame.get("edge_density") or 0.0)
                - float(prev_frame.get("edge_density") or 0.0)
            )
            prev_rgb = (prev_frame.get("color_distribution") or {}).get("rgb_mean") or [0, 0, 0]
            curr_rgb = (frame.get("color_distribution") or {}).get("rgb_mean") or [0, 0, 0]
            rgb_diff = sum(
                abs(float(c) - float(p)) for c, p in zip(curr_rgb, prev_rgb, strict=False)
            ) / (3.0 * 255.0)
            delta = min(1.0, (b_diff + e_diff + rgb_diff) / 2.0)
            window_deltas[win_idx].append(delta)
        prev_frame = frame

    for scene in scenes:
        ts = float(scene.get("timestamp_seconds") or 0.0)
        win_idx = min(num_windows - 1, max(0, int(ts // window_seconds)))
        diff_score = float(scene.get("diff_score") or 0.0)
        window_deltas[win_idx].append(diff_score)

    return [round(sum(vals) / len(vals), 4) if vals else 0.0 for vals in window_deltas]


def _compute_audio_windows_from_bundle(
    bundle: dict[str, Any],
    *,
    duration: float,
    window_seconds: int,
) -> list[float]:
    noise = bundle.get("noise_quality") or {}
    vad_segments = bundle.get("vad_segments") or []
    if not noise and not vad_segments:
        return []

    rms_dbfs = noise.get("rms_dbfs")
    base_amp = (
        max(0.0, min(1.0, 10.0 ** (float(rms_dbfs) / 20.0)))
        if isinstance(rms_dbfs, (int, float))
        else 0.0
    )

    num_windows = max(1, int(math.ceil(duration / window_seconds)))
    windows: list[float] = []
    for idx in range(num_windows):
        w_start = idx * window_seconds
        w_end = min(duration, (idx + 1) * window_seconds)
        span = max(1e-6, w_end - w_start)
        if vad_segments:
            speech_overlap = 0.0
            for seg in vad_segments:
                s0 = float(seg.get("start_seconds") or 0.0)
                s1 = float(seg.get("end_seconds") or 0.0)
                speech_overlap += max(0.0, min(w_end, s1) - max(w_start, s0))
            ratio = min(1.0, speech_overlap / span)
            windows.append(round(base_amp * (0.25 + 0.75 * ratio), 4))
        else:
            windows.append(round(base_amp, 4))
    return windows


def _compute_static_stretches(
    motion_windows: list[float],
    *,
    duration: float,
    window_seconds: int,
) -> list[tuple[float, float]]:
    if not motion_windows:
        return []
    stretches: list[tuple[float, float]] = []
    run_start: int | None = None
    for idx, mot in enumerate(motion_windows):
        if mot < 0.012:
            if run_start is None:
                run_start = idx
        elif run_start is not None:
            span = (idx - run_start) * window_seconds
            if span >= 20:
                stretches.append(
                    (
                        float(run_start * window_seconds),
                        min(duration, float(idx * window_seconds)),
                    )
                )
            run_start = None
    if run_start is not None:
        span = (len(motion_windows) - run_start) * window_seconds
        if span >= 20:
            stretches.append((float(run_start * window_seconds), duration))
    return stretches


def _compute_peak_windows(
    visual_motion_windows: list[float],
    audio_rms_windows: list[float],
    *,
    duration: float,
    window_seconds: int,
) -> list[tuple[float, float, float]]:
    if not visual_motion_windows and not audio_rms_windows:
        return []
    num_windows = max(len(visual_motion_windows), len(audio_rms_windows))
    peaks: list[tuple[float, float, float]] = []
    for idx in range(num_windows):
        start_t = float(idx * window_seconds)
        end_t = min(duration, float((idx + 1) * window_seconds))
        if end_t <= start_t:
            continue
        has_vis = idx < len(visual_motion_windows)
        has_aud = idx < len(audio_rms_windows)
        m_val = visual_motion_windows[idx] if has_vis else 0.0
        a_val = audio_rms_windows[idx] if has_aud else 0.0
        if has_vis and has_aud:
            combined = min(1.0, (m_val * 5.0) * 0.45 + (a_val * 4.0) * 0.55)
        elif has_vis:
            combined = min(1.0, m_val * 5.0)
        else:
            combined = min(1.0, a_val * 4.0)
        peaks.append((start_t, end_t, round(combined, 3)))
    return peaks


_SHARED_LOCK = threading.Lock()
_SHARED_INSTANCE: M1FeatureExtractor | None = None


def get_feature_extractor(settings: Settings | None = None) -> M1FeatureExtractor:
    """Factory function resolved by `app.services.adapters.resolve_feature_extractor()`."""
    global _SHARED_INSTANCE
    if settings is not None:
        return M1FeatureExtractor(settings)
    with _SHARED_LOCK:
        if _SHARED_INSTANCE is None:
            _SHARED_INSTANCE = M1FeatureExtractor()
        return _SHARED_INSTANCE

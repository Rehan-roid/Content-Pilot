from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.errors import BadRequestError
from app.services.ports import (
    ScriptFeatureSummary,
    ThumbnailFeatureSummary,
    VideoFeatureSummary,
)

_GREETING_FLUFF_RE = re.compile(
    r"^(hey\s+guys|hello\s+everyone|welcome\s+back|hi\s+friends|what'?s\s+up|"
    r"namaste|doston|aaj\s+ki\s+video)",
    re.IGNORECASE,
)


def _probe_video_ffprobe(path: Path) -> tuple[float, int, int, float, bool] | None:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type,width,height,r_frame_rate",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        data = json.loads(proc.stdout)
        fmt = data.get("format") or {}
        streams = data.get("streams") or []
        duration = float(fmt.get("duration") or 0.0)
        width = 0
        height = 0
        fps = 30.0
        has_audio = False
        for stream in streams:
            stype = stream.get("codec_type")
            if stype == "video" and width == 0:
                width = int(stream.get("width") or 0)
                height = int(stream.get("height") or 0)
                fps_raw = str(stream.get("r_frame_rate") or "30/1")
                if "/" in fps_raw:
                    num_s, den_s = fps_raw.split("/", 1)
                    den = float(den_s) or 1.0
                    fps = max(1.0, float(num_s) / den)
                else:
                    fps = max(1.0, float(fps_raw))
            elif stype == "audio":
                has_audio = True
        if duration <= 0.0 and width == 0:
            return None
        return duration, width, height, fps, has_audio
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _extract_audio_rms(path: Path, window_seconds: int) -> list[float]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return []
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "8000",
                    "-f",
                    "wav",
                    str(wav_path),
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 64:
                return []
            with wave.open(str(wav_path), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            if samples.size == 0 or rate <= 0:
                return []
            step = max(1, rate * window_seconds)
            windows: list[float] = []
            for start in range(0, samples.size, step):
                chunk = samples[start : start + step]
                if chunk.size == 0:
                    continue
                rms = float(np.sqrt(np.mean(np.square(chunk))))
                windows.append(round(rms, 4))
            return windows
        except (OSError, ValueError, wave.Error, subprocess.SubprocessError):
            return []


def _extract_visual_motion(
    path: Path,
    window_seconds: int,
) -> tuple[float, int, int, float, list[float]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0, 0, 0, 0.0, []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or fps > 240:
            fps = 24.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if frame_count > 0 else 0.0

        # Sample at ~1 frame per second to keep CPU latency fast even on long uploads
        sample_stride = max(1, int(round(fps)))
        diffs: list[float] = []
        prev_gray: np.ndarray[Any, Any] | None = None
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_stride == 0:
                small = cv2.resize(frame, (96, 54))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
                if prev_gray is not None:
                    diff = float(np.mean(np.abs(gray - prev_gray)) / 255.0)
                    diffs.append(diff)
                prev_gray = gray
            frame_idx += 1

        if duration <= 0.0 and frame_idx > 0:
            duration = frame_idx / fps

        motion_windows: list[float] = []
        for idx in range(0, len(diffs), window_seconds):
            chunk = diffs[idx : idx + window_seconds]
            if chunk:
                motion_windows.append(round(sum(chunk) / len(chunk), 4))
        return duration, width, height, fps, motion_windows
    finally:
        cap.release()


class LocalFeatureExtractor:
    """Real video, script, and thumbnail feature extractor using OpenCV, Pillow, and FFmpeg."""

    def extract_video_features(
        self,
        video_path: str,
        *,
        title: str | None,
        niche: str,
    ) -> VideoFeatureSummary:
        path = Path(video_path)
        if not path.exists() or path.stat().st_size == 0:
            raise BadRequestError(
                "Choose a non-empty video file first.",
                title="Empty video file",
                code="empty_video",
            )

        window_seconds = 5
        probe = _probe_video_ffprobe(path)
        cv_duration, cv_w, cv_h, cv_fps, motion_windows = _extract_visual_motion(
            path, window_seconds
        )

        if probe is not None:
            duration, width, height, fps, has_audio = probe
            if duration <= 0.0:
                duration = cv_duration
            if width == 0:
                width, height = cv_w, cv_h
        else:
            duration, width, height, fps = cv_duration, cv_w, cv_h, cv_fps
            has_audio = False

        if duration <= 0.0 or (width <= 0 and height <= 0):
            raise BadRequestError(
                "We couldn't read that video file. Try exporting as MP4 or MOV.",
                title="Unreadable video",
                code="invalid_video",
            )

        audio_rms = _extract_audio_rms(path, window_seconds) if has_audio else []
        silence_ratio = (
            round(sum(1 for rms in audio_rms if rms < 0.015) / len(audio_rms), 3)
            if audio_rms
            else 0.0
        )

        static_stretches: list[tuple[float, float]] = []
        run_start: int | None = None
        for idx, mot in enumerate(motion_windows):
            if mot < 0.012:
                if run_start is None:
                    run_start = idx
            elif run_start is not None:
                span = (idx - run_start) * window_seconds
                if span >= 20:
                    static_stretches.append(
                        (
                            float(run_start * window_seconds),
                            min(duration, float(idx * window_seconds)),
                        )
                    )
                run_start = None
        if run_start is not None:
            span = (len(motion_windows) - run_start) * window_seconds
            if span >= 20:
                static_stretches.append((float(run_start * window_seconds), duration))

        # Compute activity energy windows to identify high-interest peaks
        num_windows = max(
            len(motion_windows), len(audio_rms), max(1, int(duration // window_seconds))
        )
        peak_windows: list[tuple[float, float, float]] = []
        for idx in range(num_windows):
            m_val = motion_windows[idx] if idx < len(motion_windows) else 0.04
            a_val = audio_rms[idx] if idx < len(audio_rms) else 0.06
            combined = min(1.0, (m_val * 5.0) * 0.45 + (a_val * 4.0) * 0.55)
            start_t = float(idx * window_seconds)
            end_t = min(duration, float((idx + 1) * window_seconds))
            if end_t > start_t:
                peak_windows.append((start_t, end_t, round(combined, 3)))

        return VideoFeatureSummary(
            duration_seconds=round(duration, 2),
            width=width,
            height=height,
            fps=round(fps, 2),
            has_audio=has_audio,
            window_seconds=window_seconds,
            audio_rms_windows=audio_rms,
            visual_motion_windows=motion_windows,
            silence_ratio=silence_ratio,
            static_stretch_windows=static_stretches,
            peak_windows=peak_windows,
            title=title,
            niche=niche,
        )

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

        # Title overlap check
        if title and title.strip():
            title_words = {w.lower() for w in re.findall(r"\b\w{3,}\b", title)}
            script_words = {w.lower() for w in words if len(w) >= 3}
            title_overlap = (
                len(title_words & script_words) / len(title_words) if title_words else 0.5
            )
        else:
            title_overlap = 0.65

        # Repeated 3-gram detection
        lower_words = [w.lower() for w in words]
        trigrams = [tuple(lower_words[i : i + 3]) for i in range(max(0, len(lower_words) - 2))]
        if trigrams:
            unique_ratio = len(set(trigrams)) / len(trigrams)
            repetition_ratio = round(max(0.0, 1.0 - unique_ratio), 3)
        else:
            repetition_ratio = 0.0

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
        if len(paragraphs) <= 1:
            # Split into 4 equal logical quarters if single-block script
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

        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        p5, p95 = np.percentile(gray, [5, 95])
        contrast_spread = float((p95 - p5) / 255.0)

        mean_luma = float(np.mean(gray) / 255.0)
        # Relative luminance difference against white (#FFF) and dark (#0F0F0F) YouTube cards
        light_bg_contrast = float(abs(1.0 - mean_luma) * 0.7 + contrast_spread * 0.3)
        dark_bg_contrast = float(abs(mean_luma - 0.06) * 0.7 + contrast_spread * 0.3)

        # Center focus ratio via Laplacian sharpness
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
        h, w = gray.shape
        cy0, cy1 = int(h * 0.2), int(h * 0.8)
        cx0, cx1 = int(w * 0.2), int(w * 0.8)
        center_sharpness = float(np.mean(lap[cy0:cy1, cx0:cx1]))
        global_sharpness = max(1e-3, float(np.mean(lap)))
        center_focus_ratio = min(2.0, center_sharpness / global_sharpness)

        # Mobile 168x94 downscale readability check
        tiny = cv2.resize(gray, (168, 94), interpolation=cv2.INTER_AREA)
        tiny_edges = cv2.Canny(tiny, 80, 180)
        tiny_edge_density = float(np.mean(tiny_edges > 0))
        tiny_contrast = float(np.std(tiny) / 128.0)
        # Ideal thumbnails have crisp edges (0.04..0.22) without noisy clutter (>0.32)
        clutter_penalty = max(0.0, tiny_edge_density - 0.24) * 1.8
        small_readability_score = max(
            0.0,
            min(1.0, (tiny_contrast * 0.65 + min(tiny_edge_density * 3.0, 0.5)) - clutter_penalty),
        )

        # Bottom-right YouTube timestamp corner (72%..100% width, 75%..100% height)
        br = gray[int(h * 0.75) :, int(w * 0.72) :]
        br_edges = cv2.Canny(br, 70, 160)
        bottom_right_clutter = float(np.mean(br_edges > 0))

        # Haar cascade face detection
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

        # High-contrast text-like cluster estimation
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

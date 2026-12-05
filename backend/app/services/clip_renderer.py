"""Render selected CreatorPilot clip intervals to persistent MP4 assets."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from app.core.errors import BadRequestError


class ClipRenderError(RuntimeError):
    """Raised when FFmpeg cannot probe or render a selected clip."""


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ClipRenderError("Video rendering could not run. Please try again later.") from exc


def probe_video(source: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise ClipRenderError("FFprobe is required to validate uploaded video files.")
    result = _run(
        [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(source)]
    )
    if result.returncode:
        raise BadRequestError(
            "We couldn't read that video file. Try exporting as MP4 or MOV.",
            title="Unreadable video",
            code="invalid_video",
        )
    try:
        payload = json.loads(result.stdout)
        duration = float(payload["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise BadRequestError(
            "We couldn't read the video's duration.", title="Unreadable video", code="invalid_video"
        ) from exc
    if (
        not math.isfinite(duration)
        or duration <= 0
        or not any(s.get("codec_type") == "video" for s in payload.get("streams", []))
    ):
        raise BadRequestError(
            "The uploaded file has no readable video stream.",
            title="Unreadable video",
            code="invalid_video",
        )
    payload["duration_seconds"] = duration
    return payload


def render_clip(
    source: Path,
    destination: Path,
    *,
    start_s: float,
    end_s: float,
    source_duration_s: float,
    face_detections: list[dict[str, Any]] | None = None,
    transcript_segments: list[dict[str, Any]] | None = None,
    width: int = 1080,
    height: int = 1920,
    caption_font_size: int = 22,
    caption_color: str = "white",
    burn_subtitles: bool = True,
) -> float:
    """Render one exact interval, using timed face detections when available."""
    if (
        not math.isfinite(start_s)
        or not math.isfinite(end_s)
        or start_s < 0
        or end_s <= start_s
        or end_s > source_duration_s + 0.05
    ):
        raise BadRequestError(
            "A selected clip has invalid timestamps for this video.",
            title="Invalid clip timestamps",
            code="invalid_clip_timestamps",
        )
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ClipRenderError(
            "FFmpeg is required to create video clips. Install it and make it available on PATH."
        )
    duration = min(end_s, source_duration_s) - start_s
    # Center on the largest temporally relevant face cluster when M1 supplied
    # detections; otherwise retain the full-height center crop.
    x_center = 0.5
    relevant: list[tuple[float, float, float]] = []
    for detection in face_detections or []:
        at = detection.get("timestamp_seconds")
        box = detection.get("bbox_norm_xywh")
        if (
            isinstance(at, (int, float))
            and start_s <= float(at) <= end_s
            and isinstance(box, list)
            and len(box) >= 4
        ):
            try:
                cx, cy = float(box[0]) + float(box[2]) / 2, float(box[1]) + float(box[3]) / 2
                if 0 <= cx <= 1 and 0 <= cy <= 1:
                    relevant.append((cx, cy, float(detection.get("face_area_ratio") or 0)))
            except (TypeError, ValueError):
                continue
    if relevant:
        weight = sum(max(area, 0.001) for _, _, area in relevant)
        x_center = sum(x * max(area, 0.001) for x, _, area in relevant) / weight
        y_center = sum(y * max(area, 0.001) for _, y, area in relevant) / weight
    else:
        y_center = 0.5
    # Scale-to-fill then crop; the crop is shifted only when face evidence exists.
    crop_x = "(iw-ow)/2" if not relevant else f"min(iw-ow,max(0,(iw-ow)*{x_center:.6f}))"
    crop_y = "(ih-oh)/2" if not relevant else f"min(ih-oh,max(0,(ih-oh)*{y_center:.6f}))"
    filters = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}:{crop_x}:{crop_y},setsar=1,fps=30"
    )
    captions: list[dict[str, Any]] = []
    for segment in (transcript_segments or []) if burn_subtitles else []:
        try:
            left, right = float(segment["start_seconds"]), float(segment["end_seconds"])
            text = str(segment["text"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if text and right > left and right > start_s and left < end_s:
            captions.append(
                {
                    "start": max(0, left - start_s),
                    "end": min(duration, right - start_s),
                    "text": text,
                }
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="clip-render-", dir=destination.parent) as temp_dir:
            if captions:
                subtitle_file = Path(temp_dir) / "captions.ass"

                def ass_stamp(seconds: float) -> str:
                    centiseconds = int(round(seconds * 100))
                    hours, centiseconds = divmod(centiseconds, 360_000)
                    minutes, centiseconds = divmod(centiseconds, 6_000)
                    secs, centiseconds = divmod(centiseconds, 100)
                    return f"{hours}:{minutes:02}:{secs:02}.{centiseconds:02}"

                primary_color = "&H0000FFFF" if caption_color == "yellow" else "&H00FFFFFF"
                script_info = (
                    "[Script Info]\nScriptType: v4.00+\n"
                    f"PlayResX: {width}\nPlayResY: {height}\nScaledBorderAndShadow: yes\n\n"
                    "[V4+ Styles]\n"
                    "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,"
                    "BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,"
                    "BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
                    f"Style: Default,Arial,{max(12, min(48, caption_font_size))},{primary_color},"
                    "&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,48,48,120,1\n\n"
                    "[Events]\n"
                    "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
                )
                dialogue_rows = []
                for row in captions:
                    safe_text = str(row["text"]).replace("\r", " ").replace("\n", " ")
                    safe_text = safe_text.replace("{", "").replace("}", "").replace("\\", " ")
                    dialogue_rows.append(
                        f"Dialogue: 0,{ass_stamp(row['start'])},{ass_stamp(row['end'])},"
                        f"Default,,0,0,0,,{safe_text}"
                    )
                subtitle_file.write_text(
                    script_info + "\n".join(dialogue_rows) + "\n",
                    encoding="utf-8",
                )
                escaped = (
                    str(subtitle_file.resolve())
                    .replace("\\", "/")
                    .replace(":", r"\:")
                    .replace("'", r"\'")
                )
                filters += f",subtitles='{escaped}'"
            command = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start_s:.6f}",
                "-i",
                str(source),
                "-t",
                f"{duration:.6f}",
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-vf",
                filters,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-af",
                "aresample=async=1:first_pts=0",
                "-movflags",
                "+faststart",
                "-sn",
                str(destination),
            ]
            result = _run(command)
            if result.returncode:
                raise ClipRenderError("FFmpeg couldn't render one of the selected moments.")
        if not destination.is_file() or destination.stat().st_size == 0:
            raise ClipRenderError("FFmpeg did not produce a playable video file.")
        output = probe_video(destination)
        if abs(float(output["duration_seconds"]) - duration) > 0.5:
            raise ClipRenderError("The rendered clip duration did not match the selected interval.")
        return float(output["duration_seconds"])
    except Exception:
        destination.unlink(missing_ok=True)
        raise

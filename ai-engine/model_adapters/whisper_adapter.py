"""Local faster-whisper model adapter implementation (Phase 2A).

Provides lazy initialization, CPU-first device resolution with optional CUDA
acceleration, strict offline/no-auto-download enforcement, and local Whisper
speech-to-text transcription.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

from foundation import (
    AIEngineError,
    AIEngineSettings,
    BaseModelAdapter,
    FeatureExtractionError,
    MediaInputError,
    ModelLoadError,
    ModelSpec,
    require_optional_dependency,
    resolve_device,
    validate_media_file,
)


class WhisperAdapter(BaseModelAdapter):
    """Lazy adapter for local ``faster-whisper`` models."""

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        model_name: str | None = None,
        local_path: Path | None = None,
        compute_type: str | None = None,
    ) -> None:
        cfg = settings or AIEngineSettings()
        resolved_path = local_path if local_path is not None else cfg.model_dir / "whisper"
        self.compute_type = compute_type
        spec = ModelSpec(
            model_name=model_name or cfg.whisper_model_name,
            backend="faster-whisper",
            device=cfg.device,
            local_path=resolved_path,
            allow_download=cfg.allow_model_download,
            offline_mode=cfg.offline_mode,
        )
        super().__init__(spec=spec, settings=cfg)

    def _resolve_ct2_device(self) -> str:
        resolved = resolve_device(self.spec.device)
        if resolved == "mps":
            if self.spec.device == "auto":
                return "cpu"
            raise ModelLoadError(
                "faster-whisper does not support MPS; configure 'cpu' or 'cuda'.",
                context={"requested_device": self.spec.device},
            )
        return resolved

    def _resolve_compute_type(self, device: str) -> str:
        if self.compute_type is not None:
            return self.compute_type
        return "float16" if device == "cuda" else "int8"

    def _resolve_model_source(self) -> tuple[str, bool]:
        """Locate local CTranslate2 weights or authorize download only if permitted."""
        local_files_only = self.spec.offline_mode or not self.spec.allow_download
        local_path = self.spec.local_path

        if local_path is not None:
            if (local_path / "model.bin").is_file():
                return str(local_path), True

            named_dir = local_path / self.spec.model_name
            if (named_dir / "model.bin").is_file():
                return str(named_dir), True

            hf_matches = list(
                local_path.glob(
                    f"models--*faster-whisper*{self.spec.model_name}*/snapshots/*/model.bin"
                )
            )
            if hf_matches:
                return str(hf_matches[0].parent), True

        if local_files_only:
            raise ModelLoadError(
                "Local faster-whisper model weights (model.bin) were not found and "
                "automatic downloads are disabled.",
                context={
                    "model_name": self.spec.model_name,
                    "local_path": str(local_path) if local_path is not None else None,
                    "offline_mode": self.spec.offline_mode,
                    "allow_download": self.spec.allow_download,
                },
            )

        return self.spec.model_name, False

    def _load_model(self) -> Any:
        self._validate_load_policy()
        device = self._resolve_ct2_device()
        faster_whisper = require_optional_dependency(
            "faster_whisper",
            purpose="local Whisper transcription",
        )
        model_source, local_files_only = self._resolve_model_source()
        compute_type = self._resolve_compute_type(device)

        kwargs: dict[str, Any] = {
            "device": device,
            "compute_type": compute_type,
            "local_files_only": local_files_only,
        }
        if self.spec.local_path is not None and not local_files_only:
            self.spec.local_path.mkdir(parents=True, exist_ok=True)
            kwargs["download_root"] = str(self.spec.local_path)

        try:
            return faster_whisper.WhisperModel(model_source, **kwargs)
        except Exception as exc:
            raise ModelLoadError(
                "Failed to initialize local faster-whisper model.",
                context={
                    "model_name": self.spec.model_name,
                    "device": device,
                    "compute_type": compute_type,
                    "local_files_only": local_files_only,
                },
            ) from exc

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe a local audio file using the lazy-loaded Whisper model."""
        resolved_audio = validate_audio_input(audio_path)
        if not self.is_loaded:
            self.load()

        try:
            raw_segments, info = self._model.transcribe(
                str(resolved_audio),
                language=language,
            )
            segments: list[dict[str, Any]] = []
            for idx, seg in enumerate(raw_segments):
                text = str(getattr(seg, "text", "")).strip()
                if not text:
                    continue
                start_sec = float(getattr(seg, "start", 0.0))
                end_sec = float(getattr(seg, "end", start_sec))
                segments.append(
                    {
                        "id": idx,
                        "start": round(start_sec, 6),
                        "end": round(max(start_sec, end_sec), 6),
                        "text": text,
                    }
                )
        except AIEngineError:
            raise
        except Exception as exc:
            raise FeatureExtractionError(
                "Whisper transcription failed for input audio.",
                context={"audio": resolved_audio.name, "model_name": self.spec.model_name},
            ) from exc

        detected_language = getattr(info, "language", language)
        duration = getattr(info, "duration", None)
        return {
            "language": detected_language,
            "duration_seconds": float(duration) if duration is not None else None,
            "segments": segments,
            "text": " ".join(seg["text"] for seg in segments),
        }


def validate_audio_input(audio_path: Path | str) -> Path:
    """Validate that an audio file exists, is non-empty, and (for WAV) has frames."""
    resolved = validate_media_file(audio_path, label="audio")
    if resolved.suffix.lower() == ".wav":
        try:
            with wave.open(str(resolved), "rb") as wav_handle:
                if wav_handle.getnframes() <= 0 or wav_handle.getframerate() <= 0:
                    raise MediaInputError(
                        "Input WAV audio file contains zero audio frames.",
                        context={"audio": resolved.name},
                    )
        except wave.Error as exc:
            raise MediaInputError(
                "Input WAV audio file is invalid or corrupt.",
                context={"audio": resolved.name},
            ) from exc
    return resolved

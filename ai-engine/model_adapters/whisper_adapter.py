"""Local OpenAI Whisper model adapter scaffold (Phase 1).

Prepares lazy initialization, CPU-first device resolution, and offline-safe
model-loading conventions for local speech-to-text transcription. Model weight
downloading and Whisper inference are intentionally deferred to Phase 2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from foundation import (
    AIEngineSettings,
    BaseModelAdapter,
    ModelLoadError,
    ModelSpec,
    require_optional_dependency,
    resolve_device,
)


class WhisperAdapter(BaseModelAdapter):
    """Lazy adapter interface for local OpenAI Whisper models."""

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        model_name: str | None = None,
        local_path: Path | None = None,
    ) -> None:
        cfg = settings or AIEngineSettings()
        resolved_path = local_path if local_path is not None else cfg.model_dir / "whisper"
        spec = ModelSpec(
            model_name=model_name or cfg.whisper_model_name,
            backend="openai-whisper",
            device=cfg.device,
            local_path=resolved_path,
            allow_download=cfg.allow_model_download,
            offline_mode=cfg.offline_mode,
        )
        super().__init__(spec=spec, settings=cfg)

    def _load_model(self) -> Any:
        self._validate_load_policy()
        device = resolve_device(self.spec.device)
        require_optional_dependency("whisper", purpose="local Whisper transcription")
        if (self.spec.offline_mode or not self.spec.allow_download) and (
            self.spec.local_path is None or not self.spec.local_path.exists()
        ):
            raise ModelLoadError(
                "Local Whisper weights path is unavailable while downloads are prohibited.",
                context={
                    "model_name": self.spec.model_name,
                    "device": device,
                    "local_path": str(self.spec.local_path),
                },
            )
        raise NotImplementedError("Whisper model loading is deferred to Phase 2.")

    def transcribe(self, audio_path: Path) -> dict[str, Any]:
        """Transcribe a local audio file using the loaded Whisper model (Phase 2)."""
        raise NotImplementedError("Whisper transcription is not implemented in Phase 1.")

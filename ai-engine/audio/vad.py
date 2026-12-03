"""Voice activity detection (VAD) implementation using local Silero VAD (Phase 2B).

Provides lazy local Silero VAD model loading with CPU-first execution, strict
offline/no-auto-download safeguards, bounded-memory waveform reading, and
timestamped speech-segment ``FeatureRecord`` outputs.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

from foundation import (
    AIEngineError,
    AIEngineSettings,
    BaseFeatureExtractor,
    FeatureExtractionError,
    FeatureRecord,
    MediaInputError,
    ModelLoadError,
    require_optional_dependency,
    resolve_device,
    validate_audio_file,
)

_VAD_SAMPLE_RATE = 16000
_MIN_VAD_SAMPLES = 512
_DEFAULT_MAX_AUDIO_SECONDS = 1800.0


class VoiceActivityDetector(BaseFeatureExtractor):
    """Detects speech and non-speech intervals in local audio via Silero VAD."""

    module_name = "audio.vad"

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        local_path: Path | None = None,
    ) -> None:
        super().__init__(settings)
        self._explicit_local_path = local_path
        self._vad_model: Any = None
        self._vad_backend: str | None = None
        self._device: str = "cpu"

    @property
    def is_loaded(self) -> bool:
        """Whether the Silero VAD model is currently loaded in memory."""
        return self._vad_model is not None

    def unload(self) -> None:
        """Release the loaded Silero VAD model from memory."""
        self._vad_model = None
        self._vad_backend = None

    def _resolve_vad_device(self) -> str:
        resolved = resolve_device(self.settings.device)
        if resolved == "mps":
            if self.settings.device == "auto":
                return "cpu"
            raise ModelLoadError(
                "Silero VAD supports 'cpu' or 'cuda' execution, not 'mps'.",
                context={"requested_device": self.settings.device},
            )
        return resolved

    def _find_local_model_file(self) -> Path | None:
        candidate_names = (
            f"{self.settings.vad_model_name}.jit",
            f"{self.settings.vad_model_name}.pt",
            "silero_vad.jit",
            "silero_vad.pt",
        )
        if self._explicit_local_path is not None:
            if self._explicit_local_path.is_file():
                return self._explicit_local_path
            if self._explicit_local_path.is_dir():
                for filename in candidate_names:
                    path = self._explicit_local_path / filename
                    if path.is_file():
                        return path
                raise ModelLoadError(
                    "Explicitly configured Silero VAD directory does not contain a valid "
                    ".jit or .pt model file.",
                    context={
                        "local_path": str(self._explicit_local_path),
                        "expected_filenames": list(candidate_names),
                    },
                )
            raise ModelLoadError(
                "Configured local Silero VAD path does not exist.",
                context={"local_path": str(self._explicit_local_path)},
            )

        candidate_dir = self.settings.model_dir / "vad"
        if candidate_dir.is_dir():
            for filename in candidate_names:
                path = candidate_dir / filename
                if path.is_file():
                    return path
        return None

    def load(self) -> None:
        """Lazy-load Silero VAD from local package assets or local model file."""
        if self._vad_model is not None:
            return

        if self.settings.offline_mode and self.settings.allow_model_download:
            raise ModelLoadError(
                "Model download cannot be enabled while offline_mode is active.",
                context={"model_name": self.settings.vad_model_name},
            )

        local_file = self._find_local_model_file()
        torch = require_optional_dependency("torch", purpose="Silero voice activity detection")
        self._device = self._resolve_vad_device()

        if local_file is not None:
            try:
                model = torch.jit.load(str(local_file), map_location=self._device)
                model.eval()
                self._vad_model = model
                self._vad_backend = "torch-jit-local"
                return
            except Exception as exc:
                raise ModelLoadError(
                    "Failed to load local Silero VAD TorchScript weights.",
                    context={"local_path": str(local_file), "device": self._device},
                ) from exc

        silero_vad = require_optional_dependency(
            "silero_vad",
            purpose="local Silero voice activity detection",
        )
        try:
            model = silero_vad.load_silero_vad()
            if hasattr(model, "to"):
                model = model.to(self._device)
            if hasattr(model, "eval"):
                model.eval()
            self._vad_model = model
            self._vad_backend = "silero-vad-package"
        except Exception as exc:
            raise ModelLoadError(
                "Failed to initialize local Silero VAD model.",
                context={"model_name": self.settings.vad_model_name, "device": self._device},
            ) from exc

    def _load_mono_16k(
        self,
        audio_path: Path,
        *,
        max_duration_seconds: float | None,
    ) -> tuple[Any, float]:
        """Decode local audio into bounded mono float32 samples at 16 kHz."""
        np = require_optional_dependency("numpy", purpose="audio waveform decoding")

        if audio_path.suffix.lower() == ".wav":
            waveform, sample_rate = self._read_wav_bounded(
                audio_path,
                np=np,
                max_duration_seconds=max_duration_seconds,
            )
            if sample_rate != _VAD_SAMPLE_RATE:
                scipy_signal = require_optional_dependency(
                    "scipy.signal",
                    purpose="resampling WAV audio to 16 kHz for Silero VAD",
                )
                divisor = math.gcd(_VAD_SAMPLE_RATE, sample_rate)
                up = _VAD_SAMPLE_RATE // divisor
                down = sample_rate // divisor
                waveform = scipy_signal.resample_poly(waveform, up, down).astype(np.float32)
            actual_duration = float(len(waveform) / _VAD_SAMPLE_RATE)
            return waveform, actual_duration

        librosa = require_optional_dependency(
            "librosa",
            purpose="decoding non-WAV audio for Silero VAD",
        )
        waveform, _ = librosa.load(
            str(audio_path),
            sr=_VAD_SAMPLE_RATE,
            mono=True,
            dtype=np.float32,
            duration=max_duration_seconds,
        )
        if waveform.size == 0:
            raise MediaInputError(
                "Input audio contains zero samples.",
                context={"audio": audio_path.name},
            )
        actual_duration = float(len(waveform) / _VAD_SAMPLE_RATE)
        return waveform, actual_duration

    @staticmethod
    def _read_wav_bounded(
        audio_path: Path,
        *,
        np: Any,
        max_duration_seconds: float | None,
    ) -> tuple[Any, int]:
        try:
            with wave.open(str(audio_path), "rb") as wav_handle:
                nchannels = wav_handle.getnchannels()
                sampwidth = wav_handle.getsampwidth()
                sample_rate = wav_handle.getframerate()
                nframes = wav_handle.getnframes()
                if nframes <= 0 or sample_rate <= 0 or nchannels <= 0:
                    raise MediaInputError(
                        "Input WAV audio contains invalid stream parameters.",
                        context={"audio": audio_path.name},
                    )
                if sampwidth not in (1, 2, 3, 4):
                    raise MediaInputError(
                        "Unsupported WAV PCM sample width.",
                        context={"audio": audio_path.name, "sampwidth": sampwidth},
                    )

                frames_to_read = nframes
                if max_duration_seconds is not None:
                    frames_to_read = min(nframes, int(max_duration_seconds * sample_rate))

                chunk_frames = 32768
                remaining = frames_to_read
                chunks: list[Any] = []
                while remaining > 0:
                    batch = wav_handle.readframes(min(chunk_frames, remaining))
                    if not batch:
                        break
                    decoded = decode_pcm_bytes(
                        batch, sampwidth=sampwidth, nchannels=nchannels, np=np
                    )
                    mono = decoded.mean(axis=1) if nchannels > 1 else decoded.reshape(-1)
                    chunks.append(mono.astype(np.float32, copy=False))
                    remaining -= len(mono)
        except wave.Error as exc:
            raise MediaInputError(
                "Input WAV audio file is corrupt or unreadable.",
                context={"audio": audio_path.name},
            ) from exc

        if not chunks:
            raise MediaInputError(
                "Input WAV audio contains zero readable frames.",
                context={"audio": audio_path.name},
            )
        return np.concatenate(chunks), sample_rate

    def detect(
        self,
        audio_path: Path,
        *,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        max_duration_seconds: float | None = _DEFAULT_MAX_AUDIO_SECONDS,
    ) -> list[FeatureRecord]:
        """Identify timestamped speech segments in seconds using Silero VAD."""
        if not math.isfinite(threshold) or threshold <= 0.0 or threshold >= 1.0:
            raise MediaInputError(
                "Silero VAD threshold must be strictly between 0.0 and 1.0.",
                context={"threshold": threshold},
            )
        if max_duration_seconds is not None and (
            not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0.0
        ):
            raise MediaInputError(
                "max_duration_seconds must be positive when specified.",
                context={"max_duration_seconds": max_duration_seconds},
            )

        resolved_audio = validate_audio_file(audio_path)
        self.load()

        torch = require_optional_dependency("torch", purpose="Silero voice activity detection")
        silero_vad = require_optional_dependency(
            "silero_vad",
            purpose="Silero speech timestamp extraction",
        )
        np = require_optional_dependency("numpy", purpose="Silero VAD audio preparation")

        waveform, actual_duration = self._load_mono_16k(
            resolved_audio,
            max_duration_seconds=max_duration_seconds,
        )

        # Silero VAD operates on 512-sample windows at 16 kHz (32 ms).
        # Very short clips are zero-padded only to complete one frame, and output
        # timestamps are clamped strictly to the real clip duration.
        if len(waveform) < _MIN_VAD_SAMPLES:
            waveform = np.pad(waveform, (0, _MIN_VAD_SAMPLES - len(waveform)))

        try:
            tensor = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
            if self._device != "cpu":
                tensor = tensor.to(self._device)
            with torch.no_grad():
                raw_timestamps = silero_vad.get_speech_timestamps(
                    tensor,
                    self._vad_model,
                    threshold=threshold,
                    sampling_rate=_VAD_SAMPLE_RATE,
                    min_speech_duration_ms=min_speech_duration_ms,
                    min_silence_duration_ms=min_silence_duration_ms,
                    return_seconds=True,
                )
        except AIEngineError:
            raise
        except Exception as exc:
            raise FeatureExtractionError(
                "Silero VAD inference failed for input audio.",
                context={"audio": resolved_audio.name},
            ) from exc

        provenance = self.build_provenance(
            "silero_vad",
            model_id=self.settings.vad_model_name,
            model_version=self._vad_backend or "silero-vad",
        )

        records: list[FeatureRecord] = []
        for idx, segment in enumerate(raw_timestamps):
            start_sec = max(0.0, min(actual_duration, float(segment["start"])))
            end_sec = max(start_sec, min(actual_duration, float(segment["end"])))
            if end_sec <= start_sec:
                continue
            records.append(
                FeatureRecord(
                    name="speech_segment",
                    value={
                        "segment_index": idx,
                        "start_seconds": round(start_sec, 6),
                        "end_seconds": round(end_sec, 6),
                        "duration_seconds": round(end_sec - start_sec, 6),
                    },
                    unit="seconds",
                    provenance=provenance,
                )
            )

        self.logger.debug(
            "Detected %d speech segments in '%s' (threshold=%.3f)",
            len(records),
            resolved_audio.name,
            threshold,
        )
        return records


def decode_pcm_bytes(raw_bytes: bytes, *, sampwidth: int, nchannels: int, np: Any) -> Any:
    """Decode raw PCM WAV frame bytes into float32 samples scaled to [-1.0, 1.0]."""
    if sampwidth == 1:
        samples = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 3)
        int32_vals = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        sign_mask = int32_vals & 0x800000
        int32_vals = int32_vals - (sign_mask << 1)
        samples = int32_vals.astype(np.float32) / 8388608.0
    else:
        samples = np.frombuffer(raw_bytes, dtype="<i4").astype(np.float32) / 2147483648.0

    return samples.reshape(-1, nchannels)

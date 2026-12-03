"""Audio noise and recording quality analysis implementation (Phase 2B).

Computes measurable signal-to-noise ratio (SNR), clipping rate, peak level,
RMS loudness, crest factor, and noise floor from local audio using streaming
bounded-memory chunk accumulation.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

from audio.vad import decode_pcm_bytes
from foundation import (
    AIEngineError,
    BaseFeatureExtractor,
    FeatureRecord,
    MediaInputError,
    get_logger,
    require_optional_dependency,
    validate_audio_file,
)

logger = get_logger(__name__)

_DEFAULT_CLIPPING_THRESHOLD = 0.99
_DEFAULT_MAX_AUDIO_SECONDS = 1800.0
_FRAME_WINDOW_SECONDS = 0.020
_MIN_DBFS_FLOOR = -120.0


class NoiseQualityAnalyzer(BaseFeatureExtractor):
    """Computes objective audio quality signals such as SNR, clipping, and loudness."""

    module_name = "audio.noise_quality"

    def analyze(
        self,
        audio_path: Path,
        *,
        clipping_threshold: float = _DEFAULT_CLIPPING_THRESHOLD,
        max_duration_seconds: float | None = _DEFAULT_MAX_AUDIO_SECONDS,
    ) -> list[FeatureRecord]:
        """Measure noise floor, SNR, clipping, and loudness metrics."""
        if not math.isfinite(clipping_threshold) or not (0.0 < clipping_threshold <= 1.0):
            raise MediaInputError(
                "clipping_threshold must be in the interval (0.0, 1.0].",
                context={"clipping_threshold": clipping_threshold},
            )
        if max_duration_seconds is not None and (
            not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0.0
        ):
            raise MediaInputError(
                "max_duration_seconds must be positive when specified.",
                context={"max_duration_seconds": max_duration_seconds},
            )

        resolved_audio = validate_audio_file(audio_path)
        np = require_optional_dependency("numpy", purpose="audio noise quality analysis")

        if resolved_audio.suffix.lower() == ".wav":
            stats = self._analyze_wav_streaming(
                resolved_audio,
                np=np,
                clipping_threshold=clipping_threshold,
                max_duration_seconds=max_duration_seconds,
            )
        else:
            stats = self._analyze_via_librosa(
                resolved_audio,
                np=np,
                clipping_threshold=clipping_threshold,
                max_duration_seconds=max_duration_seconds,
            )

        provenance = self.build_provenance("pcm_streaming_noise_quality")
        total_mono = int(stats["total_mono_samples"])
        total_channel_samples = int(stats["total_channel_samples"])
        sample_rate = int(stats["sample_rate"])
        channels = int(stats["channels"])
        clipped_count = int(stats["clipped_count"])
        peak_amplitude = float(stats["peak_amplitude"])
        sum_squares = float(stats["sum_squares"])
        frame_rms_list: list[float] = stats["frame_rms_list"]

        duration_seconds = round(total_mono / sample_rate, 6)
        rms_amplitude = math.sqrt(sum_squares / total_mono) if total_mono > 0 else 0.0
        rms_dbfs = _amplitude_to_dbfs(rms_amplitude)
        peak_dbfs = _amplitude_to_dbfs(peak_amplitude)
        is_silent = peak_amplitude <= 1e-7
        crest_factor_db = 0.0 if is_silent else round(max(0.0, peak_dbfs - rms_dbfs), 6)
        clipping_ratio = (
            round(clipped_count / total_channel_samples, 6) if total_channel_samples > 0 else 0.0
        )

        snr_estimable = (not is_silent) and (len(frame_rms_list) >= 3)
        if frame_rms_list:
            frame_rms_arr = np.asarray(frame_rms_list, dtype=np.float64)
            noise_floor_rms = float(np.percentile(frame_rms_arr, 10))
            noise_floor_dbfs = _amplitude_to_dbfs(noise_floor_rms)
        else:
            noise_floor_rms = rms_amplitude
            noise_floor_dbfs = rms_dbfs

        records: list[FeatureRecord] = [
            FeatureRecord(
                name="rms_dbfs",
                value=rms_dbfs,
                unit="dBFS",
                provenance=provenance,
            ),
            FeatureRecord(
                name="peak_dbfs",
                value=peak_dbfs,
                unit="dBFS",
                provenance=provenance,
            ),
            FeatureRecord(
                name="crest_factor_db",
                value=crest_factor_db,
                unit="dB",
                provenance=provenance,
            ),
            FeatureRecord(
                name="clipped_sample_count",
                value=clipped_count,
                unit="samples",
                provenance=provenance,
            ),
            FeatureRecord(
                name="clipping_ratio",
                value=clipping_ratio,
                unit="ratio",
                provenance=provenance,
            ),
            FeatureRecord(
                name="noise_floor_dbfs",
                value=noise_floor_dbfs,
                unit="dBFS",
                provenance=provenance,
            ),
        ]

        if snr_estimable:
            signal_rms = float(np.percentile(np.asarray(frame_rms_list, dtype=np.float64), 90))
            snr_db = round(
                max(
                    0.0,
                    20.0 * math.log10(max(signal_rms, 1e-10) / max(noise_floor_rms, 1e-10)),
                ),
                6,
            )
            records.append(
                FeatureRecord(
                    name="snr_db",
                    value=snr_db,
                    unit="dB",
                    provenance=provenance,
                )
            )

        records.append(
            FeatureRecord(
                name="noise_quality_summary",
                value={
                    "duration_seconds": duration_seconds,
                    "sample_rate": sample_rate,
                    "channels": channels,
                    "is_silent": is_silent,
                    "snr_estimable": snr_estimable,
                    "analysis_frame_count": len(frame_rms_list),
                },
                unit=None,
                provenance=provenance,
            )
        )

        self.logger.debug(
            "Analyzed audio quality for '%s' (rms_dbfs=%.2f, clipping_ratio=%.6f, silent=%s)",
            resolved_audio.name,
            rms_dbfs,
            clipping_ratio,
            is_silent,
        )
        return records

    def _analyze_wav_streaming(
        self,
        audio_path: Path,
        *,
        np: Any,
        clipping_threshold: float,
        max_duration_seconds: float | None,
    ) -> dict[str, Any]:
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

                frame_win = max(1, int(round(sample_rate * _FRAME_WINDOW_SECONDS)))
                chunk_frames = frame_win * 25
                remaining = frames_to_read

                acc = _QualityAccumulator(
                    sample_rate=sample_rate,
                    channels=nchannels,
                    frame_win=frame_win,
                    clipping_threshold=clipping_threshold,
                    np=np,
                )

                while remaining > 0:
                    raw_bytes = wav_handle.readframes(min(chunk_frames, remaining))
                    if not raw_bytes:
                        break
                    decoded = decode_pcm_bytes(
                        raw_bytes,
                        sampwidth=sampwidth,
                        nchannels=nchannels,
                        np=np,
                    )
                    acc.update(decoded)
                    remaining -= decoded.shape[0]
        except wave.Error as exc:
            raise MediaInputError(
                "Input WAV audio file is corrupt or unreadable.",
                context={"audio": audio_path.name},
            ) from exc

        return acc.finalize(audio_name=audio_path.name)

    def _analyze_via_librosa(
        self,
        audio_path: Path,
        *,
        np: Any,
        clipping_threshold: float,
        max_duration_seconds: float | None,
    ) -> dict[str, Any]:
        librosa = require_optional_dependency(
            "librosa",
            purpose="decoding non-WAV audio for noise quality analysis",
        )
        try:
            waveform, sample_rate = librosa.load(
                str(audio_path),
                sr=None,
                mono=False,
                dtype=np.float32,
                duration=max_duration_seconds,
            )
        except AIEngineError:
            raise
        except Exception as exc:
            raise MediaInputError(
                "Failed to decode input audio for noise quality analysis.",
                context={"audio": audio_path.name},
            ) from exc

        arr = np.asarray(waveform, dtype=np.float32)
        if arr.size == 0:
            raise MediaInputError(
                "Input audio contains zero samples.",
                context={"audio": audio_path.name},
            )

        if arr.ndim == 1:
            samples_2d = arr.reshape(-1, 1)
        else:
            samples_2d = arr.T

        channels = int(samples_2d.shape[1])
        frame_win = max(1, int(round(int(sample_rate) * _FRAME_WINDOW_SECONDS)))
        acc = _QualityAccumulator(
            sample_rate=int(sample_rate),
            channels=channels,
            frame_win=frame_win,
            clipping_threshold=clipping_threshold,
            np=np,
        )
        chunk_size = frame_win * 25
        for start_idx in range(0, samples_2d.shape[0], chunk_size):
            acc.update(samples_2d[start_idx : start_idx + chunk_size])
        return acc.finalize(audio_name=audio_path.name)


class _QualityAccumulator:
    """Bounded streaming accumulator for audio quality statistics."""

    def __init__(
        self,
        *,
        sample_rate: int,
        channels: int,
        frame_win: int,
        clipping_threshold: float,
        np: Any,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_win = frame_win
        self.clipping_threshold = clipping_threshold
        self.np = np
        self.total_mono_samples = 0
        self.total_channel_samples = 0
        self.clipped_count = 0
        self.peak_amplitude = 0.0
        self.sum_squares = 0.0
        self.frame_rms_list: list[float] = []
        self._carryover: Any = np.empty((0,), dtype=np.float32)

    def update(self, samples_2d: Any) -> None:
        np = self.np
        if samples_2d.size == 0:
            return
        abs_samples = np.abs(samples_2d)
        self.total_channel_samples += int(samples_2d.size)
        self.clipped_count += int(np.sum(abs_samples >= self.clipping_threshold))
        chunk_peak = float(np.max(abs_samples))
        if chunk_peak > self.peak_amplitude:
            self.peak_amplitude = chunk_peak

        mono = samples_2d.mean(axis=1) if self.channels > 1 else samples_2d.reshape(-1)
        mono_f64 = mono.astype(np.float64, copy=False)
        self.total_mono_samples += int(mono_f64.size)
        self.sum_squares += float(np.sum(mono_f64 * mono_f64))

        combined = np.concatenate([self._carryover, mono]) if self._carryover.size > 0 else mono
        usable = (combined.size // self.frame_win) * self.frame_win
        if usable > 0:
            frames = combined[:usable].reshape(-1, self.frame_win).astype(np.float64, copy=False)
            rms_vals = np.sqrt(np.mean(frames * frames, axis=1))
            self.frame_rms_list.extend(float(val) for val in rms_vals)
        self._carryover = combined[usable:]

    def finalize(self, *, audio_name: str) -> dict[str, Any]:
        if self.total_mono_samples <= 0:
            raise MediaInputError(
                "Input audio contains zero readable samples.",
                context={"audio": audio_name},
            )
        return {
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "total_mono_samples": self.total_mono_samples,
            "total_channel_samples": self.total_channel_samples,
            "clipped_count": self.clipped_count,
            "peak_amplitude": self.peak_amplitude,
            "sum_squares": self.sum_squares,
            "frame_rms_list": self.frame_rms_list,
        }


def _amplitude_to_dbfs(amplitude: float) -> float:
    if amplitude <= 1e-6 or not math.isfinite(amplitude):
        return _MIN_DBFS_FLOOR
    return round(max(_MIN_DBFS_FLOOR, 20.0 * math.log10(amplitude)), 6)

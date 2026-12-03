"""Acoustic and spectral audio feature extraction via Librosa (Phase 2B).

Extracts RMS energy, MFCCs, tempo, spectral centroid, spectral bandwidth,
spectral rolloff, and zero-crossing rate from local audio files with bounded
memory usage and safe handling of silence and very short clips.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from foundation import (
    AIEngineError,
    BaseFeatureExtractor,
    FeatureExtractionError,
    FeatureRecord,
    MediaInputError,
    get_logger,
    require_optional_dependency,
    validate_audio_file,
)

logger = get_logger(__name__)

_DEFAULT_MAX_AUDIO_SECONDS = 1800.0
_DEFAULT_N_FFT = 2048
_MIN_N_FFT = 64
_DEFAULT_N_MFCC = 13


class AudioFeatureExtractor(BaseFeatureExtractor):
    """Extracts acoustic and spectral signals from local audio tracks."""

    module_name = "audio.audio_features"

    def extract(
        self,
        audio_path: Path,
        *,
        sample_rate: int = 16000,
        max_duration_seconds: float | None = _DEFAULT_MAX_AUDIO_SECONDS,
    ) -> list[FeatureRecord]:
        """Extract Librosa acoustic features from local audio."""
        if sample_rate <= 0:
            raise MediaInputError(
                "sample_rate must be a positive integer.",
                context={"sample_rate": sample_rate},
            )
        if max_duration_seconds is not None and (
            not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0.0
        ):
            raise MediaInputError(
                "max_duration_seconds must be positive when specified.",
                context={"max_duration_seconds": max_duration_seconds},
            )

        resolved_audio = validate_audio_file(audio_path)
        np = require_optional_dependency("numpy", purpose="acoustic feature computation")
        librosa = require_optional_dependency("librosa", purpose="acoustic feature extraction")

        try:
            waveform, effective_sr = librosa.load(
                str(resolved_audio),
                sr=sample_rate,
                mono=True,
                dtype=np.float32,
                duration=max_duration_seconds,
            )
        except AIEngineError:
            raise
        except Exception as exc:
            raise MediaInputError(
                "Failed to decode input audio with Librosa.",
                context={"audio": resolved_audio.name},
            ) from exc

        if waveform is None or waveform.size == 0:
            raise MediaInputError(
                "Input audio contains zero samples.",
                context={"audio": resolved_audio.name},
            )

        if not bool(np.all(np.isfinite(waveform))):
            raise MediaInputError(
                "Input audio contains non-finite samples.",
                context={"audio": resolved_audio.name},
            )

        duration_seconds = float(len(waveform) / effective_sr)
        is_silent = bool(np.allclose(waveform, 0.0, atol=1e-9))

        n_fft = self._choose_n_fft(len(waveform))
        hop_length = max(16, n_fft // 4)

        # Pad ultra-short clips (< _MIN_N_FFT samples) solely so FFT windowing remains valid.
        analysis_wave = (
            np.pad(waveform, (0, _MIN_N_FFT - len(waveform)))
            if len(waveform) < _MIN_N_FFT
            else waveform
        )

        try:
            rms = librosa.feature.rms(y=analysis_wave, frame_length=n_fft, hop_length=hop_length)[0]
            centroid = librosa.feature.spectral_centroid(
                y=analysis_wave,
                sr=effective_sr,
                n_fft=n_fft,
                hop_length=hop_length,
            )[0]
            bandwidth = librosa.feature.spectral_bandwidth(
                y=analysis_wave,
                sr=effective_sr,
                n_fft=n_fft,
                hop_length=hop_length,
            )[0]
            rolloff = librosa.feature.spectral_rolloff(
                y=analysis_wave,
                sr=effective_sr,
                n_fft=n_fft,
                hop_length=hop_length,
            )[0]
            zcr = librosa.feature.zero_crossing_rate(
                y=analysis_wave,
                frame_length=n_fft,
                hop_length=hop_length,
            )[0]
            mfcc = librosa.feature.mfcc(
                y=analysis_wave,
                sr=effective_sr,
                n_mfcc=_DEFAULT_N_MFCC,
                n_fft=n_fft,
                hop_length=hop_length,
            )

            if is_silent or duration_seconds < 0.5:
                tempo_bpm = 0.0
            else:
                tempo_raw, _ = librosa.beat.beat_track(
                    y=analysis_wave,
                    sr=effective_sr,
                    hop_length=hop_length,
                )
                tempo_scalar = float(np.asarray(tempo_raw).reshape(-1)[0])
                tempo_bpm = round(tempo_scalar, 6) if math.isfinite(tempo_scalar) else 0.0
        except AIEngineError:
            raise
        except Exception as exc:
            raise FeatureExtractionError(
                "Librosa feature extraction failed for input audio.",
                context={"audio": resolved_audio.name},
            ) from exc

        provenance = self.build_provenance(
            "librosa_acoustic_features",
            model_version=getattr(librosa, "__version__", None),
        )

        mfcc_means = [_finite_float(val) for val in np.mean(mfcc, axis=1)]
        mfcc_stds = [_finite_float(val) for val in np.std(mfcc, axis=1)]

        records: list[FeatureRecord] = [
            FeatureRecord(
                name="audio_duration_seconds",
                value=round(duration_seconds, 6),
                unit="seconds",
                provenance=provenance,
            ),
            FeatureRecord(
                name="rms_energy",
                value=_summarize_series(rms, np=np),
                unit="amplitude",
                provenance=provenance,
            ),
            FeatureRecord(
                name="mfcc",
                value={
                    "n_mfcc": len(mfcc_means),
                    "mean": mfcc_means,
                    "std": mfcc_stds,
                },
                unit="coefficient",
                provenance=provenance,
            ),
            FeatureRecord(
                name="tempo_bpm",
                value=tempo_bpm,
                unit="bpm",
                provenance=provenance,
            ),
            FeatureRecord(
                name="spectral_centroid",
                value=_summarize_series(centroid, np=np),
                unit="Hz",
                provenance=provenance,
            ),
            FeatureRecord(
                name="spectral_bandwidth",
                value=_summarize_series(bandwidth, np=np),
                unit="Hz",
                provenance=provenance,
            ),
            FeatureRecord(
                name="spectral_rolloff",
                value=_summarize_series(rolloff, np=np),
                unit="Hz",
                provenance=provenance,
            ),
            FeatureRecord(
                name="zero_crossing_rate",
                value=_summarize_series(zcr, np=np),
                unit="rate",
                provenance=provenance,
            ),
        ]

        self.logger.debug(
            "Extracted %d Librosa acoustic feature records from '%s' (sr=%d, duration=%.2fs)",
            len(records),
            resolved_audio.name,
            effective_sr,
            duration_seconds,
        )
        return records

    @staticmethod
    def _choose_n_fft(num_samples: int) -> int:
        if num_samples < _MIN_N_FFT:
            return _MIN_N_FFT
        power = 2 ** int(math.floor(math.log2(num_samples)))
        return min(_DEFAULT_N_FFT, max(_MIN_N_FFT, power))


def _finite_float(value: Any) -> float:
    scalar = float(value)
    return round(scalar, 6) if math.isfinite(scalar) else 0.0


def _summarize_series(values: Any, *, np: Any) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": _finite_float(np.mean(arr)),
        "std": _finite_float(np.std(arr)),
        "min": _finite_float(np.min(arr)),
        "max": _finite_float(np.max(arr)),
    }

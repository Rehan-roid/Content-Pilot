"""Phase 2B tests for Core Audio Intelligence (VAD, Librosa, noise quality, pacing, fusion).

Tests run locally without network access or automatic model weight downloads.
Real WAV signal processing (noise quality, clipping, SNR, pacing) is executed
against generated synthetic PCM WAV fixtures; optional third-party runtimes
(``silero_vad``, ``torch``, ``librosa``) are tested via both explicit unit stubs
and conditional real-package integration tests.
"""

from __future__ import annotations

import builtins
import contextlib
import importlib.util
import math
import sys
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from audio.audio_features import AudioFeatureExtractor
from audio.emotion_features import EmotionFeatureExtractor
from audio.noise_quality import NoiseQualityAnalyzer
from audio.pacing import PacingAnalyzer
from audio.speaker_diarization import SpeakerDiarizer
from audio.vad import VoiceActivityDetector
from foundation import (
    AIEngineSettings,
    DependencyNotAvailableError,
    FeatureRecord,
    MediaInputError,
    ModelLoadError,
)
from fusion.feature_builder import FeatureBuilder


def _write_pcm_wav(
    path: Path,
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    """Write normalized float samples in [-1.0, 1.0] to a 16-bit PCM WAV fixture."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav_handle:
        wav_handle.setnchannels(channels)
        wav_handle.setsampwidth(2)
        wav_handle.setframerate(sample_rate)
        wav_handle.writeframes(pcm.tobytes())
    return path


def _make_fake_torch_and_silero(
    *,
    timestamps: list[dict[str, float]] | None = None,
) -> tuple[types.SimpleNamespace, types.SimpleNamespace, dict[str, Any]]:
    state: dict[str, Any] = {"load_calls": 0, "jit_calls": 0, "last_input_len": 0}

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

        def to(self, _device: str) -> _FakeTensor:
            return self

    class _FakeModel:
        def to(self, _device: str) -> _FakeModel:
            return self

        def eval(self) -> None:
            return None

    def _jit_load(_path: str, map_location: str = "cpu") -> _FakeModel:
        state["jit_calls"] += 1
        state["jit_device"] = map_location
        return _FakeModel()

    fake_torch = types.SimpleNamespace(
        Tensor=_FakeTensor,
        from_numpy=lambda arr: _FakeTensor(arr),
        no_grad=lambda: contextlib.nullcontext(),
        jit=types.SimpleNamespace(load=_jit_load),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )

    def _load_silero_vad() -> _FakeModel:
        state["load_calls"] += 1
        return _FakeModel()

    def _get_speech_timestamps(
        tensor: _FakeTensor,
        _model: Any,
        *,
        threshold: float,
        sampling_rate: int,
        min_speech_duration_ms: int,
        min_silence_duration_ms: int,
        return_seconds: bool,
    ) -> list[dict[str, float]]:
        state["last_input_len"] = int(tensor.arr.shape[0])
        state["last_threshold"] = threshold
        state["last_sr"] = sampling_rate
        state["return_seconds"] = return_seconds
        return list(timestamps or [])

    fake_silero = types.SimpleNamespace(
        load_silero_vad=_load_silero_vad,
        get_speech_timestamps=_get_speech_timestamps,
    )
    return fake_torch, fake_silero, state


def _make_fake_librosa(
    *,
    waveform: np.ndarray | None = None,
    sample_rate: int = 16000,
    tempo_value: float = 120.0,
) -> tuple[types.SimpleNamespace, dict[str, Any]]:
    calls: dict[str, Any] = {}

    def _load(
        _path: str,
        *,
        sr: int | None = 16000,
        mono: bool = True,
        dtype: Any = np.float32,
        duration: float | None = None,
    ) -> tuple[np.ndarray, int]:
        calls["sr"] = sr
        calls["mono"] = mono
        calls["duration"] = duration
        out_sr = sample_rate if sr is None else sr
        arr = waveform.astype(dtype) if waveform is not None else np.zeros(out_sr, dtype=dtype)
        return arr, out_sr

    def _rms(*, y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
        calls["n_fft"] = frame_length
        calls["hop_length"] = hop_length
        val = float(np.sqrt(np.mean(y * y))) if y.size else 0.0
        return np.array([[val, val]], dtype=np.float32)

    def _spectral_stat(*, y: np.ndarray, sr: int, **_kwargs: Any) -> np.ndarray:
        val = 0.0 if np.allclose(y, 0.0) else float(sr) * 0.1
        return np.array([[val, val]], dtype=np.float32)

    def _zcr(*, y: np.ndarray, **_kwargs: Any) -> np.ndarray:
        val = 0.0 if np.allclose(y, 0.0) else 0.05
        return np.array([[val, val]], dtype=np.float32)

    def _mfcc(*, y: np.ndarray, n_mfcc: int = 13, **_kwargs: Any) -> np.ndarray:
        fill = 0.0 if np.allclose(y, 0.0) else 1.5
        return np.full((n_mfcc, 4), fill, dtype=np.float32)

    def _beat_track(*, y: np.ndarray, **_kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        calls["beat_track_called"] = True
        return np.array([tempo_value], dtype=np.float32), np.array([0], dtype=np.int32)

    fake_librosa = types.SimpleNamespace(
        __version__="0.10.2-stub",
        load=_load,
        feature=types.SimpleNamespace(
            rms=_rms,
            spectral_centroid=_spectral_stat,
            spectral_bandwidth=_spectral_stat,
            spectral_rolloff=_spectral_stat,
            zero_crossing_rate=_zcr,
            mfcc=_mfcc,
        ),
        beat=types.SimpleNamespace(beat_track=_beat_track),
    )
    return fake_librosa, calls


def test_noise_quality_handles_silence_clipping_snr_and_short_clips(tmp_path: Path) -> None:
    analyzer = NoiseQualityAnalyzer(AIEngineSettings())
    sr = 16000

    # 1. Pure silence WAV
    silence_wav = _write_pcm_wav(tmp_path / "silence.wav", np.zeros(sr, dtype=np.float32))
    silence_records = {r.name: r.value for r in analyzer.analyze(silence_wav)}
    assert silence_records["rms_dbfs"] == -120.0
    assert silence_records["peak_dbfs"] == -120.0
    assert silence_records["clipping_ratio"] == 0.0
    assert "snr_db" not in silence_records
    summary = silence_records["noise_quality_summary"]
    assert isinstance(summary, dict)
    assert summary["is_silent"] is True
    assert summary["snr_estimable"] is False

    # 2. Clipped signal + quiet background frames -> measurable clipping and positive SNR
    quiet = np.full(sr // 2, 0.005, dtype=np.float32)
    t = np.arange(sr // 2, dtype=np.float32) / sr
    loud_clipped = np.clip(1.4 * np.sin(2.0 * math.pi * 440.0 * t), -1.0, 1.0)
    mixed_wav = _write_pcm_wav(tmp_path / "mixed.wav", np.concatenate([quiet, loud_clipped]))
    mixed_records = {r.name: r.value for r in analyzer.analyze(mixed_wav)}
    assert isinstance(mixed_records["clipped_sample_count"], int)
    assert mixed_records["clipped_sample_count"] > 0
    assert isinstance(mixed_records["clipping_ratio"], float)
    assert mixed_records["clipping_ratio"] > 0.0
    assert isinstance(mixed_records["snr_db"], float)
    assert mixed_records["snr_db"] > 20.0

    # 3. Very short 10 ms clip (< 3 analysis frames) -> finite metrics, no fabricated SNR
    short_samples = 0.25 * np.sin(2.0 * math.pi * 440.0 * (np.arange(160, dtype=np.float32) / sr))
    short_wav = _write_pcm_wav(tmp_path / "short.wav", short_samples)
    short_records = {r.name: r.value for r in analyzer.analyze(short_wav)}
    assert "snr_db" not in short_records
    short_rms_dbfs = short_records["rms_dbfs"]
    assert isinstance(short_rms_dbfs, float)
    assert short_rms_dbfs > -30.0
    short_summary = short_records["noise_quality_summary"]
    assert isinstance(short_summary, dict)
    assert short_summary["snr_estimable"] is False

    # 4. Invalid inputs
    with pytest.raises(MediaInputError):
        analyzer.analyze(tmp_path / "missing.wav")
    with pytest.raises(MediaInputError):
        analyzer.analyze(mixed_wav, clipping_threshold=0.0)


def test_pacing_analyzer_computes_speech_rate_pauses_and_silence() -> None:
    analyzer = PacingAnalyzer(AIEngineSettings())

    # Overlapping Whisper segments + VAD timing
    whisper_segments = [
        {"start": 1.0, "end": 3.0, "text": "Hello creators welcome"},
        {"start": 2.8, "end": 4.0, "text": "back to the channel"},
        {"start": 5.5, "end": 7.5, "text": "today we test pacing"},
    ]
    vad_segments = [
        {"start_seconds": 1.0, "end_seconds": 4.0},
        {"start_seconds": 5.5, "end_seconds": 7.5},
    ]

    records = {
        r.name: r.value
        for r in analyzer.analyze(
            whisper_segments,
            duration_seconds=10.0,
            vad_segments=vad_segments,
            min_pause_seconds=0.2,
        )
    }
    assert records["speech_duration_seconds"] == 5.0
    assert records["pause_duration_seconds"] == 5.0
    assert records["speech_ratio"] == 0.5
    assert records["leading_silence_seconds"] == 1.0
    assert records["trailing_silence_seconds"] == 2.5
    pause_dist = records["pause_distribution"]
    assert isinstance(pause_dist, dict)
    assert pause_dist["pause_count"] == 1
    assert pause_dist["mean_pause_seconds"] == 1.5
    speech_rate = records["speech_rate"]
    assert isinstance(speech_rate, dict)
    assert speech_rate["word_count"] == 11
    assert speech_rate["words_per_minute_total"] == 66.0
    assert speech_rate["words_per_minute_speaking"] == 132.0

    # VAD-only segments (no transcript text) must not invent WPM
    vad_only = {r.name: r.value for r in analyzer.analyze(vad_segments, duration_seconds=10.0)}
    assert "speech_rate" not in vad_only
    vad_summary = vad_only["pacing_summary"]
    assert isinstance(vad_summary, dict)
    assert vad_summary["has_transcript_text"] is False

    # Silence (empty segments)
    silent = {r.name: r.value for r in analyzer.analyze([], duration_seconds=5.0)}
    assert silent["speech_duration_seconds"] == 0.0
    assert silent["speech_ratio"] == 0.0
    assert silent["leading_silence_seconds"] == 5.0
    silent_pauses = silent["pause_distribution"]
    assert isinstance(silent_pauses, dict)
    assert silent_pauses["pause_count"] == 0

    # Invalid inputs
    with pytest.raises(MediaInputError):
        analyzer.analyze([], duration_seconds=0.0)
    with pytest.raises(MediaInputError):
        analyzer.analyze([{"start": 3.0, "end": 2.0}], duration_seconds=5.0)
    with pytest.raises(MediaInputError):
        analyzer.analyze([{"start": 6.0, "end": 7.0}], duration_seconds=5.0)


def test_silero_vad_lazy_loading_short_clips_resampling_and_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    detector = VoiceActivityDetector(AIEngineSettings(device="cpu"))
    assert detector.is_loaded is False

    # Missing dependency raises DependencyNotAvailableError
    real_import = builtins.__import__

    def _block_torch(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch":
            raise ImportError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    wav_16k = _write_pcm_wav(tmp_path / "speech.wav", np.zeros(16000, dtype=np.float32))
    monkeypatch.setattr(builtins, "__import__", _block_torch)
    with pytest.raises(DependencyNotAvailableError):
        detector.detect(wav_16k)
    monkeypatch.setattr(builtins, "__import__", real_import)

    # Explicit missing local_path fails with ModelLoadError without downloading
    missing_local_detector = VoiceActivityDetector(
        AIEngineSettings(),
        local_path=tmp_path / "missing_vad.jit",
    )
    with pytest.raises(ModelLoadError):
        missing_local_detector.detect(wav_16k)

    # Very short 10 ms 8 kHz WAV pads cleanly to 512 samples and clamps timestamps
    wav_8k_short = _write_pcm_wav(
        tmp_path / "short_8k.wav",
        np.ones(80, dtype=np.float32) * 0.2,
        sample_rate=8000,
    )
    fake_torch, fake_silero, state = _make_fake_torch_and_silero(
        timestamps=[{"start": 0.0, "end": 0.032}]
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "silero_vad", fake_silero)

    records = detector.detect(wav_8k_short, threshold=0.5)
    assert detector.is_loaded is True
    assert state["load_calls"] == 1
    assert state["last_input_len"] == 512
    assert len(records) == 1
    assert isinstance(records[0].value, dict)
    assert records[0].value["end_seconds"] <= 0.0105
    assert records[0].provenance.module == "audio.vad"

    detector.unload()
    assert detector.is_loaded is False

    # Local TorchScript file loads via torch.jit.load without calling package loader
    local_jit = tmp_path / "silero_vad.jit"
    local_jit.write_bytes(b"dummy-jit-file")
    local_detector = VoiceActivityDetector(AIEngineSettings(), local_path=local_jit)
    local_records = local_detector.detect(wav_16k, threshold=0.5)
    assert state["jit_calls"] == 1
    assert state["jit_device"] == "cpu"
    assert len(local_records) == 1

    # Invalid thresholds
    with pytest.raises(MediaInputError):
        detector.detect(wav_16k, threshold=0.0)
    with pytest.raises(MediaInputError):
        detector.detect(wav_16k, threshold=1.0)


def test_audio_feature_extractor_librosa_silence_short_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    extractor = AudioFeatureExtractor(AIEngineSettings())
    wav_file = _write_pcm_wav(tmp_path / "tone.wav", np.zeros(16000, dtype=np.float32))

    # Missing librosa raises DependencyNotAvailableError
    real_import = builtins.__import__

    def _block_librosa(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "librosa":
            raise ImportError("No module named 'librosa'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_librosa)
    with pytest.raises(DependencyNotAvailableError):
        extractor.extract(wav_file)
    monkeypatch.setattr(builtins, "__import__", real_import)

    # Very short 32-sample clip -> safe n_fft sizing, tempo_bpm == 0.0, no NaNs
    short_wave = np.full(32, 0.1, dtype=np.float32)
    fake_librosa, calls = _make_fake_librosa(waveform=short_wave)
    monkeypatch.setitem(sys.modules, "librosa", fake_librosa)
    short_records = {r.name: r.value for r in extractor.extract(wav_file, sample_rate=16000)}
    assert calls["n_fft"] == 64
    assert calls["duration"] == 1800.0
    assert "beat_track_called" not in calls
    assert short_records["tempo_bpm"] == 0.0
    short_mfcc = short_records["mfcc"]
    assert isinstance(short_mfcc, dict)
    assert short_mfcc["n_mfcc"] == 13

    # Active 1.0s clip -> beat_track runs and extracts real tempo
    active_wave = np.full(16000, 0.2, dtype=np.float32)
    active_librosa, active_calls = _make_fake_librosa(waveform=active_wave, tempo_value=128.5)
    monkeypatch.setitem(sys.modules, "librosa", active_librosa)
    active_records = {r.name: r.value for r in extractor.extract(wav_file, sample_rate=16000)}
    assert active_calls["beat_track_called"] is True
    assert active_records["tempo_bpm"] == 128.5
    assert active_records["audio_duration_seconds"] == 1.0

    with pytest.raises(MediaInputError):
        extractor.extract(wav_file, sample_rate=0)


def test_feature_builder_integrates_phase2b_without_breaking_phase2a(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    tone = 0.3 * np.sin(2.0 * math.pi * 220.0 * t)
    audio_file = _write_pcm_wav(tmp_path / "sample.wav", tone, sample_rate=sr)

    fake_torch, fake_silero, _ = _make_fake_torch_and_silero(
        timestamps=[{"start": 0.25, "end": 1.75}]
    )
    fake_librosa, _ = _make_fake_librosa(waveform=tone, sample_rate=sr, tempo_value=110.0)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "silero_vad", fake_silero)
    monkeypatch.setitem(sys.modules, "librosa", fake_librosa)

    builder = FeatureBuilder(AIEngineSettings())
    bundle = builder.process_audio(audio_file, include_transcription=False)

    assert bundle["schema_version"] == "2a.1"
    assert bundle["media_id"] == "sample"
    assert set(bundle["modules"]) == {
        "audio.audio_features",
        "audio.noise_quality",
        "audio.pacing",
        "audio.vad",
    }
    assert len(bundle["vad_segments"]) == 1
    assert bundle["audio_features"]["tempo_bpm"] == 110.0
    assert "rms_dbfs" in bundle["noise_quality"]
    assert bundle["pacing"]["speech_duration_seconds"] == 1.5
    assert "speech_rate" not in bundle["pacing"]

    # Phase 2A FeatureBuilder.build() remains backward-compatible with mixed records
    dummy_records: list[FeatureRecord] = []
    empty_built = builder.build(dummy_records, media_id="compat-check")
    assert empty_built["vad_segments"] == []
    assert empty_built["audio_features"] == {}
    assert empty_built["noise_quality"] == {}
    assert empty_built["pacing"] == {}

    # Speaker diarization and emotion extraction remain unimplemented in Phase 2B
    with pytest.raises(NotImplementedError):
        SpeakerDiarizer(AIEngineSettings()).diarize(audio_file)
    with pytest.raises(NotImplementedError):
        EmotionFeatureExtractor(AIEngineSettings()).extract(audio_file)


@pytest.mark.skipif(
    importlib.util.find_spec("librosa") is None,
    reason="librosa is not installed in this environment",
)
def test_real_librosa_synthetic_wav_extraction(tmp_path: Path) -> None:
    """Conditional real-Librosa integration test over a synthetic PCM WAV clip."""
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
    wav_path = _write_pcm_wav(tmp_path / "real_librosa.wav", tone, sample_rate=sr)

    records = {
        r.name: r.value
        for r in AudioFeatureExtractor(AIEngineSettings()).extract(wav_path, sample_rate=sr)
    }
    assert records["audio_duration_seconds"] == pytest.approx(1.0, rel=1e-2)
    rms_energy = records["rms_energy"]
    assert isinstance(rms_energy, dict)
    assert rms_energy["mean"] > 0.0
    mfcc_val = records["mfcc"]
    assert isinstance(mfcc_val, dict)
    assert mfcc_val["n_mfcc"] == 13


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("silero_vad") is None,
    reason="torch and silero-vad are not installed in this environment",
)
def test_real_silero_vad_silence_detection(tmp_path: Path) -> None:
    """Conditional real-Silero-VAD integration test over synthetic silent WAV."""
    wav_path = _write_pcm_wav(tmp_path / "real_silence.wav", np.zeros(16000, dtype=np.float32))
    records = VoiceActivityDetector(AIEngineSettings(device="cpu")).detect(wav_path)
    assert records == []

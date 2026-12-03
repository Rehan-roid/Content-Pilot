"""Shared Phase 1 foundation for the CreatorPilot M1 AI Engine.

Provides configuration management, environment variable handling, structured
logging with secret redaction, a typed error hierarchy, CPU-first device
resolution, and lazy local model-loading conventions across all AI engine
subpackages without altering the documented directory structure.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import re
import sys
import wave
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, TextIO

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

ENGINE_LOGGER_NAME = "ai_engine"

DevicePreference = Literal["cpu", "cuda", "mps", "auto"]
ResolvedDevice = Literal["cpu", "cuda", "mps"]
AppEnvironment = Literal["development", "staging", "production", "test"]
LogLevelName = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

_SENSITIVE_KEY_TOKENS: frozenset[str] = frozenset(
    {
        "key",
        "apikey",
        "token",
        "secret",
        "password",
        "passwd",
        "pwd",
        "credential",
        "credentials",
        "auth",
        "authorization",
        "bearer",
        "cookie",
        "cookies",
        "jwt",
    }
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"((?:Bearer|Basic)\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\b(hf_[A-Za-z0-9]{8,})\b"), "[REDACTED]"),
    (re.compile(r"\b(sk-[A-Za-z0-9_\-]{8,})\b"), "[REDACTED]"),
    (re.compile(r"\b(AIza[0-9A-Za-z_\-]{12,})\b"), "[REDACTED]"),
    (re.compile(r"(://[^:\s/@]+:)([^@\s]+)(@)"), r"\1[REDACTED]\3"),
    (
        re.compile(
            r"((?:api_key|apikey|hf_token|access_token|refresh_token|auth_token|token|"
            r"client_secret|secret|password|passwd|authorization)\s*[=:]\s*)"
            r"(?:\"[^\"]*\"|'[^']*'|[^\s,;'\"]+)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
)

_REDACTED = "[REDACTED]"


def _is_sensitive_key(key: str) -> bool:
    """Check whether a mapping key name refers to a credential or secret."""
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower()
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", snake) if tok]
    return any(tok in _SENSITIVE_KEY_TOKENS for tok in tokens)


def redact_text(value: str) -> str:
    """Mask common credential and token patterns inside a log or error string."""
    masked = value
    for pattern, replacement in _SECRET_PATTERNS:
        masked = pattern.sub(replacement, masked)
    return masked


def redact_value(value: Any) -> Any:
    """Recursively redact sensitive values inside mappings, sequences, and strings."""
    if isinstance(value, Mapping):
        return redact_mapping(value)
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    if isinstance(value, set):
        return {redact_value(item) for item in value}
    if isinstance(value, frozenset):
        return frozenset(redact_value(item) for item in value)
    if isinstance(value, str):
        return redact_text(value)
    return value


def redact_mapping(data: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a recursively sanitized dictionary with sensitive values redacted."""
    if not data:
        return {}
    sanitized: dict[str, Any] = {}
    for key, val in data.items():
        key_str = str(key)
        if _is_sensitive_key(key_str):
            sanitized[key_str] = _REDACTED
        else:
            sanitized[key_str] = redact_value(val)
    return sanitized


class AIEngineError(Exception):
    """Base exception for all M1 AI Engine errors."""

    default_code: str = "AI_ENGINE_ERROR"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        safe_message = redact_text(message)
        self.code = code or self.default_code
        self.context = redact_mapping(context)
        super().__init__(safe_message)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the error into a safe structured dictionary."""
        return {
            "error_type": type(self).__name__,
            "code": self.code,
            "message": str(self),
            "context": dict(self.context),
        }


class ConfigurationError(AIEngineError):
    """Raised when configuration or environment settings are invalid."""

    default_code = "CONFIGURATION_ERROR"


class DependencyNotAvailableError(AIEngineError):
    """Raised when an optional Phase 2 runtime or model package is missing."""

    default_code = "DEPENDENCY_NOT_AVAILABLE"


class ModelLoadError(AIEngineError):
    """Raised when a local model cannot be loaded or validated."""

    default_code = "MODEL_LOAD_ERROR"


class MediaInputError(AIEngineError):
    """Raised when input media, transcript, or metadata is missing or invalid."""

    default_code = "MEDIA_INPUT_ERROR"


class FeatureExtractionError(AIEngineError):
    """Raised when feature extraction or multimodal alignment fails."""

    default_code = "FEATURE_EXTRACTION_ERROR"


class AIEngineSettings(BaseSettings):
    """Typed environment-driven settings for the AI Engine.

    Intentionally excludes API keys and Hugging Face tokens. Defaults to CPU
    execution, local-only inference, and disabled automatic model downloads.
    """

    model_config = SettingsConfigDict(
        env_prefix="AI_ENGINE_",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: AppEnvironment = Field(
        default="development",
        validation_alias=AliasChoices("AI_ENGINE_ENV", "APP_ENV"),
    )
    log_level: LogLevelName = Field(
        default="INFO",
        validation_alias=AliasChoices("AI_ENGINE_LOG_LEVEL", "LOG_LEVEL"),
    )
    log_json: bool = False
    device: DevicePreference = "cpu"
    model_dir: Path = Field(
        default=Path("var/models"),
        validation_alias=AliasChoices("AI_ENGINE_MODEL_DIR", "MODEL_DIR"),
    )
    data_dir: Path = Field(
        default=Path("var/data"),
        validation_alias=AliasChoices("AI_ENGINE_DATA_DIR", "DATA_DIR"),
    )
    allow_model_download: bool = False
    offline_mode: bool = True
    whisper_model_name: str = "base"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    clip_pretrained: str | None = None
    yunet_model_filename: str = "face_detection_yunet_2023mar.onnx"
    ocr_lang: str = "en"
    ocr_version: str = "PP-OCRv5"
    vad_model_name: str = "silero_vad"
    fasttext_model_filename: str = "lid.176.bin"
    spacy_model_name: str = "en_core_web_sm"
    sentiment_model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    text_embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    @field_validator("app_env", "device", mode="before")
    @classmethod
    def _normalize_lowercase(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator(
        "whisper_model_name",
        "clip_model_name",
        "yunet_model_filename",
        "ocr_lang",
        "ocr_version",
        "vad_model_name",
        "fasttext_model_filename",
        "spacy_model_name",
        "sentiment_model_name",
        "text_embedding_model_name",
    )
    @classmethod
    def _validate_non_empty_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Model identifier must not be empty.")
        return stripped

    @field_validator("model_dir", "data_dir")
    @classmethod
    def _validate_non_empty_path(cls, value: Path) -> Path:
        if not str(value).strip() or str(value).strip() == ".":
            raise ValueError("Configured directory path must not be empty.")
        return value

    @model_validator(mode="after")
    def _validate_offline_policy(self) -> AIEngineSettings:
        if self.offline_mode and self.allow_model_download:
            raise ValueError("allow_model_download cannot be True while offline_mode is True.")
        return self


def load_settings(
    env_file: str | Path | None = None,
    **overrides: Any,
) -> AIEngineSettings:
    """Load and validate AI Engine settings from environment and optional env file."""
    try:
        if env_file is None:
            return AIEngineSettings(**overrides)

        env_path = Path(env_file)
        if not env_path.is_file():
            raise ConfigurationError(
                "Specified environment file does not exist.",
                context={"env_file": str(env_path)},
            )

        class _EnvFileSettings(AIEngineSettings):
            model_config = SettingsConfigDict(
                env_prefix="AI_ENGINE_",
                env_file=env_path,
                extra="ignore",
                case_sensitive=False,
            )

        loaded = _EnvFileSettings(**overrides)
        return AIEngineSettings.model_validate(loaded.model_dump())
    except ValidationError as exc:
        raise ConfigurationError(
            "Invalid AI Engine configuration.",
            context={
                "validation_errors": exc.errors(
                    include_url=False,
                    include_input=False,
                )
            },
        ) from exc


class SecretRedactingFilter(logging.Filter):
    """Logging filter that masks accidental credential patterns in log output."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = redact_text(message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


class _JsonLogFormatter(logging.Formatter):
    """Minimal JSON-line formatter using the Python standard library."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    level: str = "INFO",
    *,
    json_format: bool = False,
    stream: TextIO | None = None,
    propagate: bool = False,
) -> logging.Logger:
    """Initialize the shared ``ai_engine`` logger idempotently."""
    normalized_level = level.strip().upper()
    numeric_level = logging.getLevelName(normalized_level)
    if not isinstance(numeric_level, int):
        raise ConfigurationError(
            "Unsupported log level.",
            context={"log_level": level},
        )

    logger = logging.getLogger(ENGINE_LOGGER_NAME)
    logger.setLevel(numeric_level)
    logger.propagate = propagate

    for existing_handler in list(logger.handlers):
        logger.removeHandler(existing_handler)
        existing_handler.close()

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setLevel(numeric_level)
    handler.addFilter(SecretRedactingFilter())

    if json_format:
        handler.setFormatter(_JsonLogFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S%z",
            )
        )

    logger.addHandler(handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the shared ``ai_engine`` namespace."""
    cleaned = name.strip()
    if not cleaned:
        return logging.getLogger(ENGINE_LOGGER_NAME)
    if cleaned == ENGINE_LOGGER_NAME or cleaned.startswith(f"{ENGINE_LOGGER_NAME}."):
        return logging.getLogger(cleaned)
    return logging.getLogger(f"{ENGINE_LOGGER_NAME}.{cleaned}")


def validate_media_file(media_path: Path | str, *, label: str = "media") -> Path:
    """Validate that a local media path exists, is a regular file, and is non-empty."""
    resolved = Path(media_path)
    if not resolved.exists():
        raise MediaInputError(
            f"Input {label} file does not exist.",
            context={"path": resolved.name, "label": label},
        )
    if not resolved.is_file():
        raise MediaInputError(
            f"Input {label} path is not a regular file.",
            context={"path": resolved.name, "label": label},
        )
    if resolved.stat().st_size <= 0:
        raise MediaInputError(
            f"Input {label} file is empty.",
            context={"path": resolved.name, "label": label},
        )
    return resolved


def validate_audio_file(audio_path: Path | str) -> Path:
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


def validate_timestamps_alignment(
    items: Sequence[Any],
    timestamps_seconds: Sequence[float] | None,
) -> list[float] | None:
    """Validate optional per-frame timestamps against input item sequence."""
    if timestamps_seconds is None:
        return None
    if len(timestamps_seconds) != len(items):
        raise MediaInputError(
            "timestamps_seconds length must match input item count.",
            context={"items": len(items), "timestamps": len(timestamps_seconds)},
        )
    validated: list[float] = []
    for idx, ts in enumerate(timestamps_seconds):
        val = float(ts)
        if not (val >= 0.0) or val == float("inf"):
            raise MediaInputError(
                "timestamps_seconds values must be finite and non-negative.",
                context={"index": idx, "timestamp": ts},
            )
        validated.append(round(val, 6))
    return validated


def require_optional_dependency(package_name: str, *, purpose: str) -> ModuleType:
    """Import an optional Phase 2 dependency lazily or raise a typed error."""
    try:
        return importlib.import_module(package_name)
    except ImportError as exc:
        raise DependencyNotAvailableError(
            f"Optional dependency '{package_name}' is required for {purpose}.",
            context={"package": package_name, "purpose": purpose},
        ) from exc


def resolve_device(preferred: DevicePreference = "cpu") -> ResolvedDevice:
    """Resolve execution device with CPU as default and GPU strictly optional."""
    normalized = preferred.strip().lower()
    if normalized == "cpu":
        return "cpu"

    if normalized not in ("cuda", "mps", "auto"):
        raise ConfigurationError(
            "Unsupported compute device preference.",
            context={"device": preferred},
        )

    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        if normalized == "auto":
            return "cpu"
        raise DependencyNotAvailableError(
            f"PyTorch is required to use requested device '{normalized}'.",
            context={"requested_device": normalized},
        )

    torch_mod = importlib.import_module("torch")
    if normalized == "cuda":
        if torch_mod.cuda.is_available():
            return "cuda"
        raise ModelLoadError(
            "CUDA device was requested but no CUDA runtime/GPU is available.",
            context={"requested_device": "cuda"},
        )

    if normalized == "mps":
        mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
        raise ModelLoadError(
            "MPS device was requested but MPS is not available.",
            context={"requested_device": "mps"},
        )

    # normalized == "auto"
    if torch_mod.cuda.is_available():
        return "cuda"
    mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


class ModelSpec(BaseModel):
    """Immutable specification describing a local pretrained model adapter."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    backend: str
    device: DevicePreference = "cpu"
    local_path: Path | None = None
    allow_download: bool = False
    offline_mode: bool = True

    @model_validator(mode="after")
    def _validate_policy(self) -> ModelSpec:
        if self.offline_mode and self.allow_download:
            raise ValueError("allow_download cannot be True when offline_mode is True.")
        return self


class BaseModelAdapter(ABC):
    """Base lifecycle convention for lazy local pretrained model adapters."""

    def __init__(
        self,
        spec: ModelSpec,
        settings: AIEngineSettings | None = None,
    ) -> None:
        self.spec = spec
        self.settings = settings or AIEngineSettings()
        self._model: Any = None
        self._logger = get_logger(self.__class__.__name__)

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying model weights are currently loaded in memory."""
        return self._model is not None

    def _validate_load_policy(self) -> None:
        """Enforce offline-mode and download-restriction safeguards prior to loading."""
        if self.spec.offline_mode and self.spec.allow_download:
            raise ModelLoadError(
                "Model download cannot be enabled while offline_mode is active.",
                context={"model_name": self.spec.model_name},
            )

        has_local_weights = self.spec.local_path is not None and self.spec.local_path.exists()
        if self.spec.offline_mode and not has_local_weights:
            raise ModelLoadError(
                "Local model path is required and must exist when offline_mode is enabled.",
                context={
                    "model_name": self.spec.model_name,
                    "local_path": str(self.spec.local_path) if self.spec.local_path else None,
                },
            )

        if not self.spec.allow_download and not has_local_weights:
            raise ModelLoadError(
                "Local model path is missing and automatic model downloads are disabled.",
                context={
                    "model_name": self.spec.model_name,
                    "local_path": str(self.spec.local_path) if self.spec.local_path else None,
                },
            )

    def load(self) -> None:
        """Load the local model lazily without triggering unapproved downloads."""
        if self._model is not None:
            return

        self._validate_load_policy()

        self._logger.debug(
            "Loading model adapter '%s' on device '%s' (offline_mode=%s, allow_download=%s)",
            self.spec.model_name,
            self.spec.device,
            self.spec.offline_mode,
            self.spec.allow_download,
        )
        self._model = self._load_model()

    def unload(self) -> None:
        """Release loaded model resources."""
        if self._model is None:
            return
        self._unload_model()
        self._model = None

    def metadata(self) -> dict[str, Any]:
        """Return safe operational metadata for diagnostics and provenance."""
        return redact_mapping(
            {
                "adapter": self.__class__.__name__,
                "model_name": self.spec.model_name,
                "backend": self.spec.backend,
                "device": self.spec.device,
                "loaded": self.is_loaded,
                "offline_mode": self.spec.offline_mode,
                "allow_download": self.spec.allow_download,
            }
        )

    def __enter__(self) -> BaseModelAdapter:
        self.load()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unload()

    @abstractmethod
    def _load_model(self) -> Any:
        """Instantiate and return the underlying runtime model object."""

    def _unload_model(self) -> None:
        """Optional hook for adapters that need explicit cleanup on unload."""
        return None


class FeatureProvenance(BaseModel):
    """Provenance record aligned with CreatorPilot feature-set contracts."""

    model_config = ConfigDict(frozen=True)

    module: str
    method: str
    model_id: str | None = None
    model_version: str | None = None
    extracted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class FeatureRecord(BaseModel):
    """Normalized feature container carrying provenance and optional confidence."""

    model_config = ConfigDict(frozen=True)

    name: str
    value: float | int | str | bool | list[float] | dict[str, Any]
    unit: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    provenance: FeatureProvenance


class BaseFeatureExtractor:
    """Base Phase 1 convention for modality feature extractors.

    Provides shared settings, namespaced logging, and provenance construction.
    Concrete extractors define modality-appropriate public methods (such as
    ``extract``, ``detect``, ``transcribe``, ``analyze``, ``diarize``,
    ``track``, ``build``, or ``align``).
    """

    module_name: str = ""

    def __init__(self, settings: AIEngineSettings | None = None) -> None:
        self.settings = settings or AIEngineSettings()
        self.logger = get_logger(self.module_name or self.__class__.__name__)

    def build_provenance(
        self,
        method: str,
        *,
        model_id: str | None = None,
        model_version: str | None = None,
    ) -> FeatureProvenance:
        """Create a provenance record for extracted features."""
        return FeatureProvenance(
            module=self.module_name or self.__class__.__name__,
            method=method,
            model_id=model_id,
            model_version=model_version,
        )

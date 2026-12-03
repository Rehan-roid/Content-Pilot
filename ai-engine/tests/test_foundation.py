"""Foundation tests for configuration, logging, error handling, and model conventions."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from foundation import (
    AIEngineError,
    AIEngineSettings,
    BaseModelAdapter,
    ConfigurationError,
    DependencyNotAvailableError,
    FeatureExtractionError,
    MediaInputError,
    ModelLoadError,
    ModelSpec,
    configure_logging,
    get_logger,
    load_settings,
    redact_mapping,
    redact_text,
    redact_value,
    require_optional_dependency,
    resolve_device,
)
from model_adapters.clip_adapter import CLIPAdapter
from model_adapters.whisper_adapter import WhisperAdapter


def test_settings_defaults_are_cpu_and_offline_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "AI_ENGINE_ENV",
        "APP_ENV",
        "AI_ENGINE_LOG_LEVEL",
        "LOG_LEVEL",
        "AI_ENGINE_DEVICE",
        "AI_ENGINE_MODEL_DIR",
        "MODEL_DIR",
        "AI_ENGINE_DATA_DIR",
        "DATA_DIR",
        "AI_ENGINE_ALLOW_MODEL_DOWNLOAD",
        "AI_ENGINE_OFFLINE_MODE",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = load_settings()
    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.device == "cpu"
    assert settings.model_dir == Path("var/models")
    assert settings.data_dir == Path("var/data")
    assert settings.allow_model_download is False
    assert settings.offline_mode is True


def test_settings_environment_and_env_file_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LOG_LEVEL=debug\n"
        "AI_ENGINE_DEVICE=CPU\n"
        "MODEL_DIR=custom/models\n"
        "OPENAI_API_KEY=sk-should-be-ignored\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("AI_ENGINE_LOG_LEVEL", raising=False)

    settings = load_settings(env_file=env_file)
    assert settings.log_level == "DEBUG"
    assert settings.device == "cpu"
    assert settings.model_dir == Path("custom/models")
    assert not hasattr(settings, "openai_api_key")


def test_settings_invalid_values_raise_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as missing_file_exc:
        load_settings(env_file=tmp_path / "missing.env")
    assert missing_file_exc.value.code == "CONFIGURATION_ERROR"

    with pytest.raises(ConfigurationError):
        load_settings(log_level="VERBOSE")

    with pytest.raises(ConfigurationError):
        load_settings(offline_mode=True, allow_model_download=True)

    with pytest.raises(ConfigurationError):
        load_settings(whisper_model_name="   ")


def test_logging_configuration_is_idempotent_and_redacts_secrets() -> None:
    stream = io.StringIO()
    logger = configure_logging("debug", stream=stream)
    configure_logging("info", stream=stream)
    assert len(logger.handlers) == 1

    child = get_logger("video.frame_extractor")
    assert child.name == "ai_engine.video.frame_extractor"

    child.debug("should be filtered at INFO level")
    child.info("using hf_token=hf_AbCdEfGh123456 and Bearer secretTokenValue")

    output = stream.getvalue()
    assert "should be filtered" not in output
    assert "hf_AbCdEfGh123456" not in output
    assert "secretTokenValue" not in output
    assert "[REDACTED]" in output


def test_json_logging_and_invalid_log_level() -> None:
    stream = io.StringIO()
    configure_logging("WARNING", json_format=True, stream=stream)
    get_logger("foundation").warning("disk space low api_key=sk-1234567890abcd")

    record = json.loads(stream.getvalue().strip())
    assert record["level"] == "WARNING"
    assert record["logger"] == "ai_engine.foundation"
    assert "sk-1234567890abcd" not in record["message"]
    assert "[REDACTED]" in record["message"]

    with pytest.raises(ConfigurationError):
        configure_logging("NOT_A_LEVEL")


def test_error_hierarchy_and_context_redaction() -> None:
    err = ModelLoadError(
        "Failed with token=hf_secret12345678",
        context={"model_name": "base", "hf_token": "hf_secret12345678"},
    )
    assert isinstance(err, AIEngineError)
    payload = err.to_dict()
    assert payload["error_type"] == "ModelLoadError"
    assert payload["code"] == "MODEL_LOAD_ERROR"
    assert "hf_secret12345678" not in payload["message"]
    assert payload["context"]["hf_token"] == "[REDACTED]"
    assert payload["context"]["model_name"] == "base"

    assert issubclass(DependencyNotAvailableError, AIEngineError)
    assert issubclass(MediaInputError, AIEngineError)
    assert issubclass(FeatureExtractionError, AIEngineError)
    assert redact_text("Bearer abc.def.ghi") == "Bearer [REDACTED]"
    assert redact_mapping({"api_key": "12345", "device": "cpu"}) == {
        "api_key": "[REDACTED]",
        "device": "cpu",
    }


def test_device_resolution_and_optional_dependency_guards() -> None:
    assert resolve_device("cpu") == "cpu"

    with pytest.raises(ConfigurationError):
        load_settings(device="tpu")

    with pytest.raises(DependencyNotAvailableError) as dep_exc:
        require_optional_dependency(
            "definitely_missing_phase2_package",
            purpose="unit testing",
        )
    assert dep_exc.value.code == "DEPENDENCY_NOT_AVAILABLE"


def test_nested_secret_redaction_preserves_domain_keys() -> None:
    nested = {
        "keyframes": [1, 5, 10],
        "keywords": ("creator", "pilot"),
        "headers": [
            {"Authorization": "Basic dXNlcjpwYXNz"},
            ("Bearer token-abc-123", {"x-api-key": "dummy-key-val", "apiKey": "dummy-camel"}),
        ],
        "nested_dict": {
            "dsn": "postgresql://user:supersecret@localhost:5432/db",
            "quoted": 'api_key="dummy-quoted-secret"',
            "tags": {"hf_AbCdEfGh123456", "safe-tag"},
        },
    }

    sanitized = redact_mapping(nested)
    assert sanitized["keyframes"] == [1, 5, 10]
    assert sanitized["keywords"] == ("creator", "pilot")
    assert sanitized["headers"][0]["Authorization"] == "[REDACTED]"
    assert sanitized["headers"][1][0] == "Bearer [REDACTED]"
    assert sanitized["headers"][1][1]["x-api-key"] == "[REDACTED]"
    assert sanitized["headers"][1][1]["apiKey"] == "[REDACTED]"
    assert "supersecret" not in sanitized["nested_dict"]["dsn"]
    assert "dummy-quoted-secret" not in sanitized["nested_dict"]["quoted"]
    assert "hf_AbCdEfGh123456" not in sanitized["nested_dict"]["tags"]
    assert "safe-tag" in sanitized["nested_dict"]["tags"]
    assert redact_value(["sk-1234567890", 42]) == ["[REDACTED]", 42]


class _NoOpUnloadAdapter(BaseModelAdapter):
    def _load_model(self) -> object:
        return {"loaded": True}


class _CustomUnloadAdapter(BaseModelAdapter):
    def __init__(self, spec: ModelSpec, settings: AIEngineSettings | None = None) -> None:
        super().__init__(spec=spec, settings=settings)
        self.unload_called = False

    def _load_model(self) -> object:
        return {"loaded": True}

    def _unload_model(self) -> None:
        self.unload_called = True


def test_base_adapter_unload_hook_and_download_safeguards(tmp_path: Path) -> None:
    local_weights = tmp_path / "weights"
    local_weights.mkdir()

    # Permitted: offline mode with existing local weights and default no-op _unload_model
    offline_spec = ModelSpec(
        model_name="test-local",
        backend="local",
        local_path=local_weights,
        offline_mode=True,
        allow_download=False,
    )
    with _NoOpUnloadAdapter(offline_spec) as adapter:
        assert adapter.is_loaded is True
        assert adapter.metadata()["loaded"] is True
    assert adapter.is_loaded is False

    # Custom cleanup hook runs only when loaded
    custom = _CustomUnloadAdapter(offline_spec)
    custom.unload()
    assert custom.unload_called is False
    custom.load()
    custom.unload()
    assert custom.unload_called is True

    # Prohibited: offline mode with None or missing local path
    with pytest.raises(ModelLoadError):
        _NoOpUnloadAdapter(
            ModelSpec(model_name="missing", backend="local", local_path=None, offline_mode=True)
        ).load()

    with pytest.raises(ModelLoadError):
        _NoOpUnloadAdapter(
            ModelSpec(
                model_name="missing",
                backend="local",
                local_path=tmp_path / "does-not-exist",
                offline_mode=True,
            )
        ).load()

    # Prohibited: offline_mode=False but allow_download=False and local weights missing
    with pytest.raises(ModelLoadError):
        _NoOpUnloadAdapter(
            ModelSpec(
                model_name="no-dl",
                backend="local",
                local_path=tmp_path / "does-not-exist",
                offline_mode=False,
                allow_download=False,
            )
        ).load()

    # Permitted: offline_mode=False and allow_download=False when local weights exist
    local_only_online_flag = _NoOpUnloadAdapter(
        ModelSpec(
            model_name="local-present",
            backend="local",
            local_path=local_weights,
            offline_mode=False,
            allow_download=False,
        )
    )
    local_only_online_flag.load()
    assert local_only_online_flag.is_loaded is True
    local_only_online_flag.unload()


def test_model_adapters_are_lazy_and_never_download_in_phase1(tmp_path: Path) -> None:
    settings = AIEngineSettings(device="auto", model_dir=tmp_path)
    whisper_adapter = WhisperAdapter(settings)
    clip_adapter = CLIPAdapter(settings)

    assert whisper_adapter.is_loaded is False
    assert clip_adapter.is_loaded is False
    assert whisper_adapter.metadata()["device"] == "auto"
    assert whisper_adapter.metadata()["allow_download"] is False
    assert clip_adapter.metadata()["offline_mode"] is True

    with pytest.raises(ModelLoadError):
        whisper_adapter.load()

    with pytest.raises(ModelLoadError):
        clip_adapter.load()

    with pytest.raises(ValueError):
        ModelSpec(
            model_name="base",
            backend="openai-whisper",
            offline_mode=True,
            allow_download=True,
        )

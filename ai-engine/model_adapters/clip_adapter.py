"""Local CLIP model adapter implementation via Hugging Face Transformers (Phase 2C).

Integrates ``openai/clip-vit-base-patch32`` using ``transformers`` and
``torch`` with lazy model loading, CPU-first execution, strict offline and
no-auto-download enforcement, and bounded-batch image embedding extraction.
"""

from __future__ import annotations

from collections.abc import Sequence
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

_WEIGHT_FILENAMES: tuple[str, ...] = ("model.safetensors", "pytorch_model.bin")


class CLIPAdapter(BaseModelAdapter):
    """Lazy adapter for local ``openai/clip-vit-base-patch32`` embeddings."""

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        model_name: str | None = None,
        local_path: Path | None = None,
    ) -> None:
        cfg = settings or AIEngineSettings()
        resolved_path = local_path if local_path is not None else cfg.model_dir / "clip"
        spec = ModelSpec(
            model_name=model_name or cfg.clip_model_name,
            backend="transformers-clip",
            device=cfg.device,
            local_path=resolved_path,
            allow_download=cfg.allow_model_download,
            offline_mode=cfg.offline_mode,
        )
        super().__init__(spec=spec, settings=cfg)
        self._resolved_device: str = "cpu"
        self._transformers_version: str | None = None

    @staticmethod
    def _has_hf_weights(directory: Path) -> bool:
        if not (directory / "config.json").is_file():
            return False
        return any((directory / fname).is_file() for fname in _WEIGHT_FILENAMES)

    def _resolve_model_source(self) -> tuple[str, bool]:
        """Locate local Hugging Face CLIP weights or permit download only if allowed."""
        local_files_only = self.spec.offline_mode or not self.spec.allow_download
        local_path = self.spec.local_path

        if local_path is not None and local_path.exists():
            if self._has_hf_weights(local_path):
                return str(local_path), True

            tail = self.spec.model_name.split("/")[-1]
            slug = self.spec.model_name.replace("/", "--")
            for candidate in (local_path / tail, local_path / slug):
                if self._has_hf_weights(candidate):
                    return str(candidate), True

            for snapshot_cfg in local_path.glob(f"models--{slug}/snapshots/*/config.json"):
                if self._has_hf_weights(snapshot_cfg.parent):
                    return str(snapshot_cfg.parent), True

        if local_files_only:
            raise ModelLoadError(
                "Local CLIP model weights (config.json + model.safetensors/pytorch_model.bin) "
                "were not found and automatic downloads are disabled.",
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
        device = resolve_device(self.spec.device)
        require_optional_dependency("torch", purpose="local CLIP image embeddings")
        transformers = require_optional_dependency(
            "transformers",
            purpose="loading openai/clip-vit-base-patch32",
        )
        model_source, local_files_only = self._resolve_model_source()

        load_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
        if not local_files_only and self.spec.local_path is not None:
            self.spec.local_path.mkdir(parents=True, exist_ok=True)
            load_kwargs["cache_dir"] = str(self.spec.local_path)

        try:
            processor = transformers.CLIPProcessor.from_pretrained(model_source, **load_kwargs)
            model = transformers.CLIPModel.from_pretrained(model_source, **load_kwargs)
            model = model.to(device)
            model.eval()
        except Exception as exc:
            raise ModelLoadError(
                "Failed to load pretrained CLIP model from Transformers.",
                context={
                    "model_name": self.spec.model_name,
                    "device": device,
                    "local_files_only": local_files_only,
                },
            ) from exc

        self._resolved_device = device
        self._transformers_version = getattr(transformers, "__version__", None)
        return {"model": model, "processor": processor}

    def metadata(self) -> dict[str, Any]:
        """Return safe operational metadata for CLIP adapter diagnostics."""
        base = super().metadata()
        base["resolved_device"] = self._resolved_device
        if self._transformers_version is not None:
            base["transformers_version"] = self._transformers_version
        return base

    def encode_images(
        self,
        image_paths: Sequence[Path],
        *,
        normalize: bool = True,
        batch_size: int = 8,
    ) -> list[list[float]]:
        """Encode local image frames into CLIP image embeddings."""
        if batch_size <= 0:
            raise MediaInputError(
                "batch_size must be a positive integer.",
                context={"batch_size": batch_size},
            )
        if not image_paths:
            return []

        resolved_paths = [validate_media_file(path, label="image") for path in image_paths]
        pil_image = require_optional_dependency(
            "PIL.Image", purpose="reading frame images for CLIP"
        )
        torch = require_optional_dependency("torch", purpose="CLIP image embedding inference")

        if not self.is_loaded:
            self.load()

        model = self._model["model"]
        processor = self._model["processor"]
        embeddings: list[list[float]] = []

        try:
            for start_idx in range(0, len(resolved_paths), batch_size):
                batch_paths = resolved_paths[start_idx : start_idx + batch_size]
                batch_imgs: list[Any] = []
                for path in batch_paths:
                    try:
                        with pil_image.open(path) as img:
                            batch_imgs.append(img.convert("RGB"))
                    except Exception as exc:
                        raise MediaInputError(
                            "Failed to decode image file for CLIP embedding extraction.",
                            context={"image": path.name},
                        ) from exc

                inputs = processor(images=batch_imgs, return_tensors="pt")
                if self._resolved_device != "cpu":
                    inputs = {
                        k: v.to(self._resolved_device) if hasattr(v, "to") else v
                        for k, v in inputs.items()
                    }

                with torch.no_grad():
                    features = model.get_image_features(**inputs)
                    if normalize:
                        norms = features.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
                        features = features / norms

                batch_vectors = features.detach().cpu().tolist()
                embeddings.extend([float(val) for val in vec] for vec in batch_vectors)
        except AIEngineError:
            raise
        except Exception as exc:
            raise FeatureExtractionError(
                "CLIP image embedding inference failed.",
                context={"model_name": self.spec.model_name, "image_count": len(resolved_paths)},
            ) from exc

        return embeddings

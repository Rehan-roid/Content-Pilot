"""File-based model registry: JSON artefacts plus a model card per version.

Layout::

    <root>/<model_id>/<version>.json   ->  {"card": {...}, "artefact": {...}}

JSON (not pickle) keeps artefacts inspectable and non-executable. The root
defaults to ``ml-engine/artifacts/registry`` which is git-ignored; MLflow can
replace this later behind the same ``register`` / ``load_latest`` calls.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from ml_engine.models import ScoringModel

M = TypeVar("M", bound=ScoringModel)

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "registry"


@dataclass
class ModelCard:
    model_id: str
    version: str
    trained_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    n_samples: int = 0
    dataset_fingerprint: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    baseline_metrics: dict[str, float] = field(default_factory=dict)
    notes: str = ""


def fingerprint(items: Iterable[Any]) -> str:
    """Stable short hash of the training data identity (ids + timestamps)."""
    h = hashlib.sha256()
    for item in items:
        h.update(repr(item).encode())
    return h.hexdigest()[:16]


def _version_key(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for p in version.replace("+", ".").split("."):
        parts.append(int(p) if p.isdigit() else 0)
    return tuple(parts)


class ModelRegistry:
    def __init__(self, root: str | Path = DEFAULT_ROOT) -> None:
        self.root = Path(root)

    def _dir(self, model_id: str) -> Path:
        return self.root / model_id

    def register(self, model: ScoringModel, card: ModelCard) -> Path:
        if card.model_id != model.model_id:
            raise ValueError("card and model disagree on model_id")
        target = self._dir(model.model_id) / f"{card.version}.json"
        if target.exists():
            raise FileExistsError(f"{model.model_id} {card.version} is already registered")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"card": asdict(card), "artefact": model.to_dict()}
        target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return target

    def list_versions(self, model_id: str) -> list[str]:
        folder = self._dir(model_id)
        if not folder.exists():
            return []
        return sorted((p.stem for p in folder.glob("*.json")), key=_version_key)

    def load(self, model_cls: type[M], version: str) -> tuple[M, ModelCard]:
        path = self._dir(model_cls.model_id) / f"{version}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = model_cls.from_dict(payload["artefact"])
        assert isinstance(model, model_cls)
        return model, ModelCard(**payload["card"])

    def load_latest(self, model_cls: type[M]) -> M | None:
        versions = self.list_versions(model_cls.model_id)
        if not versions:
            return None
        return self.load(model_cls, versions[-1])[0]

    def card(self, model_id: str, version: str) -> ModelCard:
        payload = json.loads((self._dir(model_id) / f"{version}.json").read_text("utf-8"))
        return ModelCard(**payload["card"])

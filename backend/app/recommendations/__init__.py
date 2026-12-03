"""Recommendations: ranking and action selection over scores.

Owner: Member 2.

Runtime bridge between the M3 backend and the M2 engines. It exposes
``get_scoring_intelligence()``, the factory that
``app.services.adapters.resolve_scoring_intelligence`` looks up, and returns
M2's own ``ScoringIntelligence`` built on:

    intelligence/            content, packaging, retention, creator radar
    recommendation-engine/   rules and ranking
    ml-engine/               models, registry and inference

The M2 sources are imported from the repository rather than re-implemented:
this module only resolves paths, registers ``ml-engine/src`` as the
``ml_engine`` package (the mapping declared in ``ml-engine/pyproject.toml``)
and returns the M2 factory. If M2 cannot be imported the error is raised, so
the caller can decide explicitly whether to degrade.
"""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

# backend/app/recommendations/__init__.py -> repository root
REPO_ROOT = Path(__file__).resolve().parents[3]


def _register_ml_engine() -> None:
    """Expose ``ml-engine/src`` as the ``ml_engine`` package without installing it."""
    if "ml_engine" in sys.modules:
        return
    src = REPO_ROOT / "ml-engine" / "src"
    entry = src / "__init__.py"
    if not entry.is_file():
        raise ModuleNotFoundError(
            f"ml-engine sources not found at {src}; run `pip install -e ml-engine`"
        )
    spec = importlib.util.spec_from_file_location(
        "ml_engine", entry, submodule_search_locations=[str(src)]
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ModuleNotFoundError("could not create the ml_engine module spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules["ml_engine"] = module
    spec.loader.exec_module(module)


def _ensure_source_roots() -> None:
    """Put the M2 trees that are not installed on the import path."""
    for path in (REPO_ROOT, REPO_ROOT / "recommendation-engine"):
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


@lru_cache(maxsize=1)
def _factory() -> Any:
    _ensure_source_roots()
    _register_ml_engine()
    # resolved at runtime: recommendation-engine/ is added to sys.path above
    from ranking.recommendation_ranker import get_scoring_intelligence as factory  # type: ignore[import-not-found]

    return factory


def bootstrap_paths() -> bool:
    """Make the M2 engines importable. Idempotent; returns False if unavailable."""
    try:
        _ensure_source_roots()
        _register_ml_engine()
    except Exception:  # pragma: no cover - reported through is_available
        return False
    return True


def get_scoring_intelligence() -> Any:
    """Return M2's ``ScoringIntelligence`` (implements ``app.services.ports``)."""
    return _factory()()


def is_available() -> bool:
    """True when the M2 engines can be imported in this environment."""
    try:
        _factory()
    except Exception:  # pragma: no cover - reported by the caller
        return False
    return True

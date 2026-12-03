"""Pytest bootstrap: make the monorepo importable without installing the engines.

The engine trees are imported from the repository rather than installed:

    ai-engine/              M1 feature extraction
    intelligence/           M2 scoring modules
    recommendation-engine/  M2 rules and ranking
    ml-engine/src           M2 models, registry, inference (package: ml_engine)

Path resolution and the ``ml_engine`` package mapping live in one place,
``app.recommendations``, so tests and the running backend resolve exactly the
same modules.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

for path in (ROOT / "ml-engine" / "src", ROOT / "recommendation-engine", ROOT, ROOT / "backend"):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.append(str(path))

from app.recommendations import bootstrap_paths  # noqa: E402

bootstrap_paths()

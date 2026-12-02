"""Pytest configuration for the CreatorPilot M1 AI Engine."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

AI_ENGINE_ROOT = Path(__file__).resolve().parent.parent
if str(AI_ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_ROOT))


@pytest.fixture(autouse=True)
def _reset_ai_engine_logger() -> Iterator[None]:
    """Ensure logger handlers configured during a test do not leak across tests."""
    yield
    logger = logging.getLogger("ai_engine")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.NOTSET)
    logger.propagate = True

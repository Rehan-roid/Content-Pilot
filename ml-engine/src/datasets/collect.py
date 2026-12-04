"""Read raw dataset rows from the files M2 already ships or a creator exports.

Accepted inputs, in the formats the data card and the training CLIs describe:

* a ``.jsonl`` / ``.jsonl.gz`` file (one JSON object per line)
* a ``.json`` / ``.json.gz`` file holding a list, or ``{"records": [...]}``
* a directory, read recursively over those four suffixes

Nothing is fetched, imputed or invented here: unreadable files raise.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, TextIO

DATASET_SUFFIXES = (".jsonl", ".jsonl.gz", ".json", ".json.gz")


def _is_dataset_file(path: Path) -> bool:
    return path.is_file() and path.name.endswith(DATASET_SUFFIXES)


def _open_text(path: Path) -> TextIO:
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _as_rows(payload: Any, path: Path) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        payload = payload.get("records")
    if not isinstance(payload, list):
        raise ValueError(f"{path}: expected a JSON array or {{'records': [...]}}")
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(payload):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: record {index} is not an object")
        rows.append(row)
    return rows


def _read_file(path: Path) -> list[dict[str, Any]]:
    if path.name.endswith((".json", ".json.gz")):
        with _open_text(path) as handle:
            return _as_rows(json.load(handle), path)

    rows: list[dict[str, Any]] = []
    with _open_text(path) as handle:
        for line_no, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: line is not a JSON object")
            rows.append(row)
    return rows


def collect_records(path: str | Path) -> list[dict[str, Any]]:
    """Load every raw row under ``path`` (file or directory)."""
    source = Path(path)
    if source.is_dir():
        files = sorted(p for p in source.rglob("*") if _is_dataset_file(p))
        if not files:
            raise FileNotFoundError(f"{source}: no .jsonl/.json dataset files found")
        rows: list[dict[str, Any]] = []
        for file in files:
            rows.extend(_read_file(file))
        return rows
    if not source.is_file():
        raise FileNotFoundError(f"{source}: dataset file not found")
    return _read_file(source)

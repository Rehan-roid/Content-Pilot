from __future__ import annotations

import ast
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2] / "app"


def _imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_every_package_has_init_docstring() -> None:
    for pkg_dir in APP_ROOT.rglob("*"):
        if not pkg_dir.is_dir() or pkg_dir.name == "__pycache__":
            continue
        init_file = pkg_dir / "__init__.py"
        assert init_file.exists(), f"Missing __init__.py in {pkg_dir}"
        tree = ast.parse(init_file.read_text(encoding="utf-8"))
        assert ast.get_docstring(tree), f"Missing package docstring in {init_file}"


def test_no_non_api_layer_imports_api() -> None:
    for py_file in APP_ROOT.rglob("*.py"):
        rel = py_file.relative_to(APP_ROOT)
        top_pkg = rel.parts[0]
        if top_pkg in {"api", "main.py"}:
            continue
        imports = _imported_modules(py_file)
        bad = [m for m in imports if m == "app.api" or m.startswith("app.api.")]
        assert not bad, f"{rel} illegally imports api/: {bad}"


def test_core_stays_free_of_higher_layers() -> None:
    core_dir = APP_ROOT / "core"
    forbidden = ("app.api", "app.db", "app.integrations", "app.services", "app.features")
    for py_file in core_dir.rglob("*.py"):
        imports = _imported_modules(py_file)
        bad = [m for m in imports if m.startswith(forbidden)]
        assert not bad, f"{py_file.name} imports forbidden layers: {bad}"


def test_no_provider_sdks_outside_llm() -> None:
    sdk_prefixes = ("openai", "anthropic", "google.generativeai", "google.genai")
    for py_file in APP_ROOT.rglob("*.py"):
        rel = py_file.relative_to(APP_ROOT)
        if rel.parts[0] == "llm":
            continue
        imports = _imported_modules(py_file)
        bad = [m for m in imports if m.startswith(sdk_prefixes)]
        assert not bad, f"{rel} imports LLM SDK outside app/llm/: {bad}"

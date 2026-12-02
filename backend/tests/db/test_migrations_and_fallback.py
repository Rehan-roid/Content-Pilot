from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError

import app.db.session as db_session
from app.core.config import Settings
from app.db.session import create_database_runtime, init_database


def test_alembic_upgrade_head_creates_all_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    repo_root = Path(__file__).resolve().parents[3]
    alembic_cfg = Config(str(repo_root / "backend" / "alembic.ini"))
    alembic_cfg.set_main_option(
        "script_location", str(repo_root / "backend" / "app" / "db" / "migrations")
    )
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")

    settings = Settings(
        app_env="test",
        database_url=db_url,
        db_fallback_to_sqlite=False,
        data_dir=tmp_path / "data",
        model_dir=tmp_path / "models",
        sqlite_fallback_path=db_path,
    )
    runtime = create_database_runtime(settings)
    try:
        tables = set(inspect(runtime.engine).get_table_names())
        assert {
            "users",
            "user_preferences",
            "channels",
            "usage_records",
            "revoked_tokens",
            "oauth_codes",
            "oauth_states",
            "ideas",
            "content_kits",
            "processing_jobs",
            "thumbnail_audits",
            "alembic_version",
        }.issubset(tables)
        init_database(runtime)
    finally:
        runtime.engine.dispose()


def test_dev_fallback_to_sqlite_when_postgres_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fallback_path = tmp_path / "fallback.db"
    real_build = db_session._build_engine

    class _FailingPostgresEngine:
        def __init__(self) -> None:
            self.disposed = False

        def connect(self) -> Any:
            raise OperationalError("SELECT 1", {}, OSError("connection refused"))

        def dispose(self) -> None:
            self.disposed = True

    failing_pg = _FailingPostgresEngine()

    def fake_build_engine(url: str, *, echo: bool = False) -> Any:
        if not url.startswith("sqlite"):
            return failing_pg
        return real_build(url, echo=echo)

    monkeypatch.setattr(db_session, "_build_engine", fake_build_engine)

    settings = Settings(
        app_env="development",
        database_url="postgresql+psycopg://creatorpilot:bad@127.0.0.1:5432/creatorpilot",
        db_fallback_to_sqlite=True,
        data_dir=tmp_path / "data",
        model_dir=tmp_path / "models",
        sqlite_fallback_path=fallback_path,
    )
    runtime = create_database_runtime(settings)
    try:
        assert failing_pg.disposed is True
        assert runtime.is_fallback is True
        assert runtime.url.startswith("sqlite:///")
    finally:
        runtime.engine.dispose()

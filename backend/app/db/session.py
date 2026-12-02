from __future__ import annotations

import logging
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Engine, create_engine, event, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.security import hash_password
from app.db.base import Base
from app.db.models import User, UserPreferences

logger = logging.getLogger(__name__)

DEMO_USER_ID = "demo-user"
DEMO_USER_EMAIL = "creator@example.com"


@dataclass
class DatabaseRuntime:
    """Active SQLAlchemy engine, session factory, and resolved URL."""

    engine: Engine
    session_factory: sessionmaker[Session]
    url: str
    is_fallback: bool = False


def _build_engine(url: str, *, echo: bool = False) -> Engine:
    connect_args: dict[str, Any] = {}
    engine_kwargs: dict[str, Any] = {"echo": echo, "future": True}

    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        engine_kwargs["connect_args"] = connect_args
    else:
        connect_args["connect_timeout"] = 3
        engine_kwargs["connect_args"] = connect_args
        engine_kwargs["pool_pre_ping"] = True
        engine_kwargs["pool_size"] = 5
        engine_kwargs["max_overflow"] = 10

    engine = create_engine(url, **engine_kwargs)

    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


def create_database_runtime(settings: Settings) -> DatabaseRuntime:
    """Create the database engine, falling back to SQLite in dev if Postgres is down."""
    settings.ensure_directories()
    primary_url = settings.database_url
    engine = _build_engine(primary_url, echo=settings.db_echo)
    is_fallback = False

    if not primary_url.startswith("sqlite"):
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except (SQLAlchemyError, OSError) as exc:
            if settings.app_env == "development" and settings.db_fallback_to_sqlite:
                engine.dispose()
                fallback_url = f"sqlite:///{settings.sqlite_fallback_path.as_posix()}"
                logger.warning(
                    "Primary database unavailable in development (%s); falling back to %s",
                    exc.__class__.__name__,
                    fallback_url,
                )
                engine = _build_engine(fallback_url, echo=settings.db_echo)
                primary_url = fallback_url
                is_fallback = True
            else:
                raise

    session_factory = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    return DatabaseRuntime(
        engine=engine,
        session_factory=session_factory,
        url=primary_url,
        is_fallback=is_fallback,
    )


def ensure_seed_data(session: Session) -> None:
    """Ensure the default demo creator user and preferences exist."""
    user = session.scalar(select(User).where(User.id == DEMO_USER_ID))
    if user is None:
        user = User(
            id=DEMO_USER_ID,
            name="CreatorPilot Demo",
            email=DEMO_USER_EMAIL,
            password_hash=hash_password("creatorpilot-demo"),
            avatar_url=None,
            plan="free",
            is_demo=True,
        )
        session.add(user)
        session.flush()

    prefs = session.scalar(select(UserPreferences).where(UserPreferences.user_id == user.id))
    if prefs is None:
        prefs = UserPreferences(
            id=f"pref_{user.id}",
            user_id=user.id,
            niche="Creator education",
            language="English",
            goal="grow",
            brief_time="07:00",
            email_brief=True,
        )
        session.add(prefs)
    session.commit()


def init_database(runtime: DatabaseRuntime) -> None:
    """Create schema tables if missing and seed baseline demo data."""
    Base.metadata.create_all(bind=runtime.engine)
    with runtime.session_factory() as session:
        ensure_seed_data(session)


def check_database_health(runtime: DatabaseRuntime) -> bool:
    """Return True when the database responds to a lightweight probe."""
    try:
        with runtime.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError:
        return False


_default_runtime: DatabaseRuntime | None = None


def get_runtime(settings: Settings | None = None) -> DatabaseRuntime:
    """Return or lazily create the process-level DatabaseRuntime."""
    global _default_runtime
    if _default_runtime is None:
        resolved = settings or get_settings()
        _default_runtime = create_database_runtime(resolved)
    return _default_runtime


def reset_runtime() -> None:
    """Dispose and clear the cached process-level runtime (used in tests/shutdown)."""
    global _default_runtime
    if _default_runtime is not None:
        _default_runtime.engine.dispose()
        _default_runtime = None


def get_db() -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy session for a single FastAPI request."""
    runtime = get_runtime()
    session = runtime.session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

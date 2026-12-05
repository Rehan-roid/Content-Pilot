from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

#: Placeholder signing key. `APP_ENV=production` refuses to start with it.
_DEV_SECRET_KEY = "dev-only-secret-key-change-in-production-min-32-bytes"


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "CreatorPilot"
    app_env: Literal["development", "test", "production"] = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"
    frontend_url: str = "http://localhost:3000"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173"

    # Database
    postgres_user: str = "creatorpilot"
    postgres_password: str = "change-me"
    postgres_db: str = "creatorpilot"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    database_url: str = "sqlite:///./var/data/creatorpilot.db"
    db_echo: bool = False
    db_fallback_to_sqlite: bool = True
    sqlite_fallback_path: Path = Path("var/data/creatorpilot.db")

    # Cache and API-quota accounting (Redis)
    redis_url: str = "redis://localhost:6379/0"
    cache_default_ttl_seconds: int = Field(default=900, ge=1)
    api_quota_window_seconds: int = Field(default=86400, ge=60)
    youtube_daily_quota_limit: int = Field(default=10000, ge=100)

    # External signal sources
    youtube_api_key: str = ""
    news_api_key: str = ""
    rss_feed_urls: str = ""

    # Security and auth
    secret_key: str = _DEV_SECRET_KEY
    access_token_expire_minutes: int = Field(default=60 * 24 * 30, ge=5)
    oauth_code_ttl_seconds: int = Field(default=300, ge=30)
    google_client_id: str = ""
    google_client_secret: str = ""
    google_redirect_uri: str = "http://localhost:8000/api/v1/auth/google/callback"
    allow_dev_google_oauth: bool = True
    auth_auto_provision_on_login: bool = True
    enforce_usage_limits: bool = True
    #: Anonymous requests resolve to the seeded demo account. Development and
    #: test only: production requires a bearer token unless explicitly enabled.
    allow_anonymous_demo_user: bool = True

    # Local artefact paths and limits
    data_dir: Path = Path("var/data")
    model_dir: Path = Path("var/models")
    max_upload_mb: int = Field(default=500, ge=1)
    max_thumbnail_mb: int = Field(default=15, ge=1)
    clip_caption_font_size: int = Field(default=22, ge=12, le=48)
    clip_caption_color: Literal["white", "yellow"] = "white"
    clip_burned_subtitles: bool = True

    def model_post_init(self, __context: Any) -> None:
        """Reject unsafe production defaults before the app starts serving."""
        if self.app_env != "production":
            return
        if self.secret_key == _DEV_SECRET_KEY:
            raise ValueError("SECRET_KEY must be set to a unique value when APP_ENV=production.")
        if "allow_anonymous_demo_user" not in self.model_fields_set:
            self.allow_anonymous_demo_user = False

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def rendered_clips_dir(self) -> Path:
        return self.data_dir / "clips"

    def cors_origin_list(self) -> list[str]:
        """Return deduplicated allowed CORS origins."""
        origins = [
            item.strip().rstrip("/") for item in self.cors_origins.split(",") if item.strip()
        ]
        frontend = self.frontend_url.strip().rstrip("/")
        if frontend and frontend not in origins:
            origins.append(frontend)
        return origins

    def rss_feed_list(self) -> list[str]:
        """Return configured RSS feed URLs."""
        return [item.strip() for item in self.rss_feed_urls.split(",") if item.strip()]

    def ensure_directories(self) -> None:
        """Create local data and model directories if absent."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.rendered_clips_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_fallback_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()

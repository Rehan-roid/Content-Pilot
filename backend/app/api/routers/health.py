from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_app_settings, get_cache_store
from app.api.schemas import HealthSchema
from app.core.config import Settings
from app.db.session import check_database_health, get_runtime
from app.integrations.cache import CacheAndQuotaStore

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthSchema)
def health_check(
    settings: Annotated[Settings, Depends(get_app_settings)],
    cache: Annotated[CacheAndQuotaStore, Depends(get_cache_store)],
) -> HealthSchema:
    """Report service, database, and cache readiness."""
    db_ok = check_database_health(get_runtime(settings))
    cache_ok = cache.ping()
    return HealthSchema(
        status="ok" if db_ok else "degraded",
        database="ok" if db_ok else "degraded",
        cache="ok" if cache_ok else "memory_fallback",
        version="0.1.0",
    )

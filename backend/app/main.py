from __future__ import annotations

import logging
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import RequestResponseEndpoint

from app.api.routers import account, auth, briefs, channels, health, media
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, request_id_ctx
from app.db.session import get_runtime, init_database, reset_runtime
from app.integrations.cache import CacheAndQuotaStore
from app.services.media_service import reconcile_stale_jobs

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the CreatorPilot FastAPI ASGI application."""
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = resolved
        resolved.ensure_directories()
        runtime = get_runtime(resolved)
        init_database(runtime)
        reconcile_stale_jobs(runtime)
        cache_store = CacheAndQuotaStore(resolved)
        application.state.cache_store = cache_store
        logger.info(
            "CreatorPilot API started (env=%s, db_fallback=%s)",
            resolved.app_env,
            runtime.is_fallback,
        )
        try:
            yield
        finally:
            cache_store.close()
            reset_runtime()

    import inspect

    fastapi_kwargs: dict[str, Any] = {
        "title": resolved.app_name,
        "version": "0.1.0",
        "description": "CreatorPilot — Creator Intelligence OS HTTP API",
        "lifespan": lifespan,
    }
    if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
        fastapi_kwargs["telemetry"] = {
            "tracing": False,
            "metrics": False,
            "logs": False,
        }
    application = FastAPI(**fastapi_kwargs)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origin_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def attach_request_context(
        request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or secrets.token_hex(6)
        token = request_id_ctx.set(req_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            response.headers["X-Request-ID"] = req_id
            logger.info(
                "%s %s -> %s (%.1fms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )
            return response
        finally:
            request_id_ctx.reset(token)

    register_exception_handlers(application)

    # Root health check + versioned `/api/v1` surface
    application.include_router(health.router)

    v1_router = APIRouter(prefix=resolved.api_v1_prefix)
    v1_router.include_router(health.router)
    v1_router.include_router(auth.router)
    v1_router.include_router(account.router)
    v1_router.include_router(channels.router)
    v1_router.include_router(briefs.router)
    v1_router.include_router(media.router)
    application.include_router(v1_router)

    return application


app = create_app()

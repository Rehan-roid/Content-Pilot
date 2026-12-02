from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

PROBLEM_MEDIA_TYPE = "application/problem+json"


class AppError(Exception):
    """Domain or HTTP error serialized as RFC 9457 Problem Details."""

    def __init__(
        self,
        detail: str,
        *,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        title: str = "Request error",
        code: str = "request_error",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.title = title
        self.detail = detail
        self.code = code
        self.headers = headers or {}


class BadRequestError(AppError):
    def __init__(
        self,
        detail: str,
        *,
        title: str = "Bad request",
        code: str = "bad_request",
    ) -> None:
        super().__init__(detail, status_code=status.HTTP_400_BAD_REQUEST, title=title, code=code)


class AuthenticationError(AppError):
    def __init__(
        self,
        detail: str = "Please sign in to continue.",
        *,
        title: str = "Authentication required",
        code: str = "authentication_failed",
    ) -> None:
        super().__init__(
            detail,
            status_code=status.HTTP_401_UNAUTHORIZED,
            title=title,
            code=code,
            headers={"WWW-Authenticate": "Bearer"},
        )


class ForbiddenError(AppError):
    def __init__(
        self,
        detail: str = "You don't have permission to perform this action.",
        *,
        title: str = "Forbidden",
        code: str = "forbidden",
    ) -> None:
        super().__init__(detail, status_code=status.HTTP_403_FORBIDDEN, title=title, code=code)


class NotFoundError(AppError):
    def __init__(
        self,
        detail: str,
        *,
        title: str = "Not found",
        code: str = "not_found",
    ) -> None:
        super().__init__(detail, status_code=status.HTTP_404_NOT_FOUND, title=title, code=code)


class ConflictError(AppError):
    def __init__(
        self,
        detail: str,
        *,
        title: str = "Conflict",
        code: str = "conflict",
    ) -> None:
        super().__init__(detail, status_code=status.HTTP_409_CONFLICT, title=title, code=code)


class PayloadTooLargeError(AppError):
    def __init__(
        self,
        detail: str,
        *,
        title: str = "File too large",
        code: str = "payload_too_large",
    ) -> None:
        super().__init__(
            detail,
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            title=title,
            code=code,
        )


class QuotaExceededError(AppError):
    def __init__(
        self,
        detail: str,
        *,
        title: str = "Monthly limit reached",
        code: str = "quota_exceeded",
    ) -> None:
        super().__init__(
            detail,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            title=title,
            code=code,
        )


class ExternalServiceError(AppError):
    def __init__(
        self,
        detail: str = "An external data source couldn't be reached right now. Try again shortly.",
        *,
        title: str = "Upstream service unavailable",
        code: str = "external_service_error",
    ) -> None:
        super().__init__(
            detail,
            status_code=status.HTTP_502_BAD_GATEWAY,
            title=title,
            code=code,
        )


def problem_response(
    *,
    status_code: int,
    title: str,
    detail: str,
    code: str,
    instance: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Construct an RFC 9457 `application/problem+json` response."""
    payload: dict[str, Any] = {
        "type": f"https://creatorpilot.dev/errors/{code.replace('_', '-')}",
        "title": title,
        "status": status_code,
        "detail": detail,
        "code": code,
    }
    if instance:
        payload["instance"] = instance
    return JSONResponse(
        status_code=status_code,
        content=payload,
        media_type=PROBLEM_MEDIA_TYPE,
        headers=headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register RFC 9457 handlers for domain, validation, HTTP, and unhandled errors."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        return problem_response(
            status_code=exc.status_code,
            title=exc.title,
            detail=exc.detail,
            code=exc.code,
            instance=str(request.url.path),
            headers=exc.headers,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "The request couldn't be completed."
        code_map = {
            400: "bad_request",
            401: "authentication_failed",
            403: "forbidden",
            404: "not_found",
            405: "method_not_allowed",
            413: "payload_too_large",
            429: "rate_limited",
        }
        code = code_map.get(exc.status_code, f"http_{exc.status_code}")
        return problem_response(
            status_code=exc.status_code,
            title="Request error" if exc.status_code < 500 else "Server error",
            detail=detail,
            code=code,
            instance=str(request.url.path),
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        messages: list[str] = []
        for err in exc.errors():
            loc = [str(part) for part in err.get("loc", []) if part not in {"body", "query"}]
            field = ".".join(loc) if loc else "input"
            msg = str(err.get("msg", "Invalid value"))
            messages.append(f"{field}: {msg}")
        detail = "; ".join(messages) if messages else "Check the submitted fields and try again."
        return problem_response(
            status_code=422,
            title="Validation failed",
            detail=detail,
            code="validation_error",
            instance=str(request.url.path),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
        return problem_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            title="Something went wrong",
            detail="We hit an unexpected issue on our side. Please try again in a moment.",
            code="internal_error",
            instance=str(request.url.path),
        )
